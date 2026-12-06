import abc
import inspect
import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import quantize_dynamic, QuantType

from ww_trainer.feats import WavInput, ensure_wav_list, BaseExtractor, OnnxFeatureExtractor
from ww_trainer.pretrained import featurizer_metadata
from ww_trainer.utils import embed_onnx_metadata

logger = logging.getLogger(__name__)


def _accepts_phoneme_ids(fn) -> bool:
    """Return True if *fn* has a ``phoneme_ids`` parameter (duck-typing check)."""
    try:
        return "phoneme_ids" in inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return False


def _accepts_lengths(fn) -> bool:
    """Return True if *fn* has a ``lengths`` parameter (pools over real frames only)."""
    try:
        return "lengths" in inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return False


def frames_for_samples(lengths: torch.Tensor, n_samples: int, n_frames: int) -> torch.Tensor:
    """Real step count of each row after a layer maps *n_samples* steps to *n_frames*.

    Args:
        lengths: ``[B]`` real length of each row, out of *n_samples*.
        n_samples: Padded length of the input axis.
        n_frames: Length of the output axis.

    Returns:
        ``[B]`` int64 counts in ``[1, n_frames]``. An output step that straddles
        the end of the real input is not counted: it has seen padding.
    """
    lengths = torch.as_tensor(lengths, dtype=torch.float64)
    frames = torch.floor(lengths * n_frames / max(1, n_samples))
    return frames.clamp(1, n_frames).long()


def time_mask(lengths: Optional[torch.Tensor], n_in: int, n_out: int,
              device: "torch.device") -> Optional[torch.Tensor]:
    """``[B, n_out]`` boolean mask of real steps, or ``None`` when *lengths* is ``None``.

    *lengths* counts input frames out of *n_in*; a layer that changed the time
    axis to *n_out* steps keeps the same proportion.
    """
    if lengths is None:
        return None
    steps = frames_for_samples(lengths, n_in, n_out).to(device)
    return torch.arange(n_out, device=device)[None, :] < steps[:, None]


def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor], dim: int = 1) -> torch.Tensor:
    """Mean of *x* over time axis *dim* counting only steps where *mask* is true.

    *mask* is ``[B, T]`` (see :func:`time_mask`); ``None`` averages every step.
    """
    if mask is None:
        return x.mean(dim=dim)
    shape = [mask.shape[0]] + [1] * (x.dim() - 1)
    shape[dim] = mask.shape[1]
    m = mask.reshape(shape).to(x.dtype)
    return (x * m).sum(dim=dim) / m.sum(dim=dim).clamp(min=1.0)


class ClassifierHead(torch.nn.Module):
    def __init__(self, input_size: int, sample_rate: int = 16000, device="auto") -> None:
        super().__init__()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.sample_rate = sample_rate
        self.device = torch.device(device)
        self.input_size = input_size

    def _apply(self, fn: "Callable") -> "ClassifierHead":
        """Override to keep ``self.device`` in sync with ``.to()``/``.cuda()``/``.cpu()``."""
        result = super()._apply(fn)
        for p in self.parameters():
            self.device = p.device
            break
        return result

    @abc.abstractmethod
    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @abc.abstractmethod
    def embed(self, feats: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def export_to_onnx(self, out: str, quantize: bool = False, dynamo=False, metadata: dict = None):
        import onnx

        dummy_features = torch.zeros(1, 200, self.input_size, device=self.device)

        dynamic_axes = {
            "input_features": {0: "batch_size", 1: "T_features"},
            "logits": {0: "batch_size"},
        }

        torch.onnx.export(
            self,
            (dummy_features,),
            out,
            input_names=["input_features"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=18,
            do_constant_folding=True,
            dynamo=dynamo,
            verbose=False,

            training=torch.onnx.TrainingMode.EVAL
        )
        onnx_model = onnx.load(out)
        onnx.checker.check_model(onnx_model)
        logger.info("Exported ONNX model to %s", out)

        if metadata:
            embed_onnx_metadata(out, metadata)

        if quantize:
            out_int8 = str(Path(out).with_stem(Path(out).stem + "_int8"))
            quantize_dynamic(out, out_int8,
                             op_types_to_quantize=["MatMul", "Gemm"],
                             weight_type=QuantType.QInt8)
            if metadata:
                embed_onnx_metadata(out_int8, metadata)
            logger.info("Quantized ONNX model saved to %s", out_int8)


class BaseWakeModel(nn.Module):
    """Abstract base for wake models providing device handling and utility helpers.

    Subclasses must implement `preprocess`, `forward`, and `embed`.
    """

    def __init__(self,
                 feature_extractor: BaseExtractor,
                 classifier: ClassifierHead,
                 sample_rate: int = 16000,
                 device: str = "auto",
                 text_extractor: Optional["OnnxTextExtractor"] = None,
                 keyword: Optional[str] = None) -> None:
        super().__init__()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device: torch.device = torch.device(device)
        self.sample_rate = sample_rate
        self.feature_extractor = feature_extractor
        self.classifier = classifier
        self.text_extractor = text_extractor  # Optional[OnnxTextExtractor]
        self.keyword = keyword                # stored for metadata / export only
        # Cache inspect result — classifier is fixed after init
        self._classifier_takes_phoneme_ids: bool = _accepts_phoneme_ids(classifier.forward)
        self._classifier_takes_lengths: bool = _accepts_lengths(classifier.forward)
        self._frame_counts: dict = {}
        self.to(self.device)

    def _apply_text_conditioning(
        self,
        feats: torch.Tensor,
        wavs: list,
        text_token_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Append text embedding channels to audio features if text_extractor is set.

        Args:
            feats: Audio features ``[B, T, F]``.
            wavs: Original wav list — used only to determine ``B`` when
                ``token_ids`` is ``None`` (inference with cached embedding).
            text_token_ids: Optional ``[B, seq_len]`` int64 keyword phoneme IDs.
                When provided, the ONNX encoder runs per-batch (training / zero-shot).
                When ``None``, falls back to the cached embedding from
                :meth:`~ww_trainer.feats.OnnxTextExtractor.precompute`.

        Returns:
            ``[B, T, F]`` when no text extractor, ``[B, T, F+D]`` otherwise.
        """
        if self.text_extractor is None:
            return feats
        text_emb = self.text_extractor(wavs, token_ids=text_token_ids)  # [B, 1, D]
        text_emb = text_emb.to(feats.device)                             # align devices
        text_emb = text_emb.expand(-1, feats.shape[1], -1)              # [B, T, D]
        return torch.cat([feats, text_emb], dim=-1)                      # [B, T, F+D]

    # --- forward / embed ---
    def features(self, wavs: WavInput,
                 lengths: Optional[torch.Tensor] = None,
                 text_token_ids: Optional[torch.Tensor] = None,
                 ) -> "tuple[torch.Tensor, Optional[torch.Tensor]]":
        """Return ``(features [B, T, F], frame_lengths [B] or None)`` for a batch.

        ``wavs`` is a list of 1-D waveforms, a padded ``[B, samples]`` tensor, or
        features already extracted by this model's extractor as a padded
        ``[B, T, F]`` tensor (as :class:`~ww_trainer.feature_store.FeatureStore`
        batches are). ``lengths`` holds the real length of each row, in samples
        for waveforms and in frames for features; a list of waveforms of
        different lengths carries its own. Heads that accept ``lengths`` pool
        over real frames only.
        """
        if isinstance(wavs, torch.Tensor) and wavs.dim() == 3:
            feats = wavs.to(self.device)
            wav_list = list(feats)
            frame_lengths = lengths
        else:
            wav_list = ensure_wav_list(wavs)
            feats = self.feature_extractor(wav_list)
            n_samples = [w.shape[-1] for w in wav_list]
            if lengths is None and len(set(n_samples)) > 1:
                lengths = torch.tensor(n_samples)
            frame_lengths = None
            if lengths is not None:
                frame_lengths = torch.tensor([self.frames_for(int(n)) for n in lengths])
                frame_lengths = frame_lengths.clamp(1, feats.shape[1])
        feats = self._apply_text_conditioning(feats, wav_list, text_token_ids)
        return feats, frame_lengths

    @torch.no_grad()
    def frames_for(self, n_samples: int) -> int:
        """Frames the extractor produces for *n_samples* of audio (measured once per length)."""
        if n_samples not in self._frame_counts:
            silence = torch.zeros(n_samples, device=self.feature_extractor.device)
            self._frame_counts[n_samples] = int(self.feature_extractor([silence]).shape[1])
        return self._frame_counts[n_samples]

    def classify(self, feats: torch.Tensor,
                 frame_lengths: Optional[torch.Tensor] = None,
                 text_token_ids: Optional[torch.Tensor] = None,
                 embed: bool = False) -> torch.Tensor:
        """Run the head on features: ``[B]`` logits, or ``[B, D]`` embeddings when *embed*."""
        fn = self.classifier.embed if embed else self.classifier.forward
        kwargs = {}
        if self._classifier_takes_phoneme_ids:
            kwargs["phoneme_ids"] = text_token_ids
        if frame_lengths is not None and self._classifier_takes_lengths:
            kwargs["lengths"] = frame_lengths.to(feats.device)
        return fn(feats, **kwargs)

    def forward(self, wavs: WavInput,
                text_token_ids: Optional[torch.Tensor] = None,
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Run the full model: extract features, optionally condition on text, classify.

        Args:
            wavs: Audio input — list of 1-D tensors or a padded ``[B, T]`` tensor —
                or precomputed ``[B, T, F]`` features (see :meth:`features`).
            text_token_ids: Optional ``[B, seq_len]`` int64 phoneme IDs.
                Pass per-batch keyword IDs during multi-keyword training; omit
                for single-keyword inference (uses precomputed cache).
            lengths: Optional ``[B]`` real length of each padded row
                (``Batch.lengths`` from :func:`~ww_trainer.dataset.collate_fn`).

        Returns:
            ``[B]`` raw logits (pre-sigmoid).
        """
        feats, frame_lengths = self.features(wavs, lengths, text_token_ids)
        return self.classify(feats, frame_lengths, text_token_ids)

    def embed(self, wavs: WavInput,
              text_token_ids: Optional[torch.Tensor] = None,
              lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return embeddings for metric losses.

        Args:
            wavs: Audio input or precomputed features, as for :meth:`forward`.
            text_token_ids: Optional per-batch keyword phoneme IDs.
            lengths: Optional ``[B]`` real length of each padded row.

        Returns:
            ``[B, D]`` embeddings.
        """
        feats, frame_lengths = self.features(wavs, lengths, text_token_ids)
        return self.classify(feats, frame_lengths, text_token_ids, embed=True)

    # --- convenience ---
    def load_checkpoint(self, ckpt_path: str) -> None:
        state = torch.load(ckpt_path, map_location=self.device)
        try:
            self.load_state_dict(state, strict=False)
        except Exception:
            if isinstance(state, dict) and "model" in state:
                self.load_state_dict(state["model"], strict=False)
            else:
                raise

    def save_checkpoint(self, ckpt_path: str):
        torch.save(self.state_dict(), ckpt_path)

    def forward_streaming(self, audio_chunk: torch.Tensor,
                          cache: "SlidingFeatureCacheTensor",
                          smoother: "Optional[PredictionSmoother]" = None) -> float:
        """Process one audio chunk with a rolling feature cache.

        Args:
            audio_chunk: 1-D float32 tensor (one chunk of audio at self.sample_rate).
            cache: SlidingFeatureCacheTensor instance — updated in-place.
            smoother: Optional ``PredictionSmoother`` for temporal smoothing.

        Returns:
            Sigmoid probability as a Python float (smoothed if smoother provided).
        """
        from ww_trainer.feats import SlidingFeatureCacheTensor  # noqa: F401 (type only)
        feats = self.feature_extractor([audio_chunk])   # [1, T_new, F]
        cached = cache(feats.squeeze(0))                # [T_window, F]
        logit = self.classifier.forward(cached.unsqueeze(0))  # [1]
        prob = torch.sigmoid(logit).item()
        if smoother is not None:
            prob = smoother.update(prob)
        return prob

    def infer(self, audio: np.ndarray) -> float:
        """Single-waveform inference returning sigmoid(logit)."""
        if audio.ndim != 1:
            raise ValueError("audio must be 1-D numpy array")
        wav_tensor = torch.tensor(audio, dtype=torch.float32)
        logits = self.forward([wav_tensor])
        prob = torch.sigmoid(logits).item() if isinstance(logits, torch.Tensor) else float(logits)
        return float(prob)

    def export_to_onnx(self, out: str,
                       simplify: bool = False,
                       quantize: bool = False,
                       export_featurizer: bool = False,
                       metadata: dict = None) -> None:
        """Export the head to ONNX (and, with *export_featurizer*, the extractor).

        A pretrained featurizer is recorded in the head's metadata by registry
        name and revision (see :func:`~ww_trainer.pretrained.featurizer_metadata`)
        so inference rebuilds it without being given the featurizer file.
        """
        metadata = {**featurizer_metadata(self.feature_extractor), **(metadata or {})} or None
        # usually featurizer was already exported previously, only head missing
        self.classifier.export_to_onnx(out, quantize=quantize, dynamo=simplify, metadata=metadata)
        if export_featurizer:
            f_out = out.replace(".onnx", "") + "_featurizer.onnx"
            self.feature_extractor.export_to_onnx(f_out, quantize=quantize, metadata=metadata)

    @property
    def streamable(self) -> bool:
        """Whether a stateful streaming head can be exported and run on this model.

        The head must be a unidirectional single-layer :class:`GruClassifierHead`
        with no text conditioning, and an ONNX featurizer must reproduce its
        frames from a bounded window of past audio.
        """
        head = self.classifier
        ext = self.feature_extractor
        return (type(head) is GruClassifierHead and not head.gru.bidirectional
                and head.gru.num_layers == 1 and self.text_extractor is None
                and not (isinstance(ext, OnnxFeatureExtractor) and not ext.streaming))

    def export_streaming_onnx(self, out: str, window: int = 50, metadata: dict = None) -> None:
        """Export the stateful streaming head (see :meth:`GruClassifierHead.export_streaming_onnx`).

        The featurizer is recorded as in :meth:`export_to_onnx`, so
        :meth:`~ww_trainer.inference.OnnxStreamingWakeWord.from_head` needs only
        the exported file.
        """
        metadata = {**featurizer_metadata(self.feature_extractor), **(metadata or {})}
        self.classifier.export_streaming_onnx(out, window=window, metadata=metadata)


def batch_forward(model: nn.Module, batch, embed: bool = False) -> torch.Tensor:
    """Logits (or embeddings, with *embed*) for a :func:`~ww_trainer.dataset.collate_fn` batch.

    A :class:`BaseWakeModel` also gets the batch's keyword IDs and ``lengths``,
    so text-conditioned heads see their keyword and padded frames are left out
    of pooling; any other module is called on the batch tensor.
    """
    fn = model.embed if embed else model
    if isinstance(model, BaseWakeModel):
        return fn(batch[0], text_token_ids=batch[3], lengths=batch.lengths)
    return fn(batch[0])


# ---------------------- classifier heads ----------------------


class FfnClassifierHead(ClassifierHead):
    """HuBERT-based wake-word detector (feedforward head)."""

    def __init__(self, sample_rate: int = 16000,
                 hidden_dim: int = 128,
                 dropout=0.2,
                 device: str = "auto",
                 input_size=None) -> None:
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        super().__init__(sample_rate=sample_rate, device=device,  input_size=input_size)
        self.sequential = nn.Sequential(nn.Linear(self.input_size, hidden_dim),
                                        nn.ReLU(),
                                        nn.Dropout(dropout),
                                        nn.Linear(hidden_dim, 1))

    def forward(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        pooled = masked_mean(feats, time_mask(lengths, feats.shape[1], feats.shape[1], feats.device))
        return self.sequential(pooled).squeeze(-1)

    def embed(self, feats: WavInput, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        pooled = masked_mean(feats, time_mask(lengths, feats.shape[1], feats.shape[1], feats.device))
        return F.relu(self.sequential[0](pooled))


class OCSVMHead(ClassifierHead):
    """Two-stage wake-word head: FFN backbone + One-Class SVM decision boundary.

    Stage 1 — normal training loop with BCE/focal loss; backbone learns discriminative embeddings.
    Stage 2 — call :meth:`fit_ocsvm` after training to fit an OCSVM on positive embeddings.
    The OCSVM decision function is stored as torch buffers so :meth:`export_to_onnx` works
    without any sklearn dependency at inference time.

    Args:
        input_size: Feature dimension from the upstream extractor.
        sample_rate: Audio sample rate (Hz).
        device: Torch device string or ``"auto"``.
        hidden_dim: Intermediate FFN width.
        embed_dim: Output embedding dimension (input to OCSVM).
        dropout: Dropout probability in the backbone.
        nu: OCSVM ``nu`` parameter (upper bound on fraction of outliers).
        kernel: OCSVM kernel — ``"rbf"`` (default), ``"linear"``, ``"poly"``,
            or ``"sigmoid"``. All four are implemented in pure PyTorch and are
            ONNX-exportable. Kernel parameters are stored as buffers after
            :meth:`fit_ocsvm` so no sklearn is needed at inference time.
        gamma: Kernel coefficient passed to sklearn. ``"scale"`` (default) lets
            sklearn compute ``1 / (n_features × X.var())`` from the training
            embeddings; that exact value is stored as a buffer after fitting.
        degree: Degree for the ``"poly"`` kernel (ignored for other kernels).
        coef0: Independent term for ``"poly"`` and ``"sigmoid"`` kernels.
    """

    _SUPPORTED_KERNELS = frozenset({"rbf", "linear", "poly", "sigmoid"})

    def __init__(
        self,
        input_size: int,
        sample_rate: int = 16000,
        device: str = "auto",
        hidden_dim: int = 128,
        embed_dim: int = 64,
        dropout: float = 0.1,
        nu: float = 0.1,
        kernel: str = "rbf",
        gamma: "Union[str, float]" = "scale",
        degree: int = 3,
        coef0: float = 0.0,
    ) -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        if kernel not in self._SUPPORTED_KERNELS:
            raise ValueError(
                f"kernel={kernel!r} is not supported. Choose from: "
                + ", ".join(sorted(self._SUPPORTED_KERNELS))
            )
        self.embed_dim = embed_dim
        self._nu = nu
        self._kernel = kernel
        self._gamma = gamma
        self._degree_init = degree
        self._coef0_init = coef0
        self.backbone = nn.Sequential(
            nn.Linear(input_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )
        # Support-vector buffers — populated by fit_ocsvm(); zeros = unfitted sentinel.
        # All-zero SVs produce constant-zero decision scores before fitting.
        self.register_buffer("_sv_vectors", torch.zeros(1, embed_dim))
        self.register_buffer("_sv_weights", torch.zeros(1))
        self.register_buffer("_rho", torch.zeros(1))
        # Kernel parameter buffers — exact values stored after fitting.
        # Sentinels are reasonable defaults but produce zero scores with zero SVs.
        self.register_buffer("_gamma_val", torch.tensor(1.0 / embed_dim))
        self.register_buffer("_degree_val", torch.tensor(float(degree)))
        self.register_buffer("_coef0_val", torch.tensor(coef0))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        # The support-vector count is set by fit_ocsvm(); size the buffers to
        # the checkpoint so a fitted head loads into a fresh one.
        for name in ("_sv_vectors", "_sv_weights"):
            if prefix + name in state_dict:
                setattr(self, name, torch.empty_like(state_dict[prefix + name],
                                                     device=getattr(self, name).device))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _kernel_vals(self, emb: torch.Tensor) -> torch.Tensor:
        """Compute kernel matrix K(emb, support_vectors) — pure torch, ONNX-safe.

        Args:
            emb: ``[B, embed_dim]`` embeddings.

        Returns:
            ``[B, N]`` kernel evaluations against the N support vectors.
        """
        dot = emb @ self._sv_vectors.T  # [B, N]
        if self._kernel == "linear":
            return dot
        if self._kernel == "poly":
            return (self._gamma_val * dot + self._coef0_val) ** self._degree_val
        if self._kernel == "sigmoid":
            return torch.tanh(self._gamma_val * dot + self._coef0_val)
        # rbf (default)
        sq_x = (emb ** 2).sum(dim=1, keepdim=True)   # [B, 1]
        sq_sv = (self._sv_vectors ** 2).sum(dim=1)    # [N]
        sq_dist = sq_x + sq_sv - 2.0 * dot            # [B, N]
        return torch.exp(-self._gamma_val * sq_dist)

    def forward(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute wake-word score.

        Before fitting, all SV buffers are zero, producing a constant-zero score.
        After :meth:`fit_ocsvm`, returns the OCSVM decision value.

        Args:
            feats: ``[B, T, F]`` feature frames.
            lengths: Optional ``[B]`` real frame count of each row.

        Returns:
            ``[B]`` scores (positive = inlier / wake-word after fitting).
        """
        emb = self.embed(feats, lengths)                  # [B, embed_dim]
        k = self._kernel_vals(emb)                        # [B, N]
        return (k * self._sv_weights).sum(dim=1) - self._rho.squeeze()

    def embed(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return backbone embeddings.

        Args:
            feats: ``[B, T, F]`` feature frames.
            lengths: Optional ``[B]`` real frame count of each row.

        Returns:
            ``[B, embed_dim]`` embeddings.
        """
        mask = time_mask(lengths, feats.shape[1], feats.shape[1], feats.device)
        return self.backbone(masked_mean(feats, mask))

    def fit_ocsvm(self, dataloader: "torch.utils.data.DataLoader",
                  model: Optional["BaseWakeModel"] = None) -> None:
        """Fit the OCSVM on positive-class embeddings from *dataloader*.

        Requires ``scikit-learn``. After fitting, all kernel parameters (support
        vectors, dual coefficients, bias, gamma, degree, coef0) are stored as
        torch buffers so subsequent ONNX export needs no sklearn.

        **Always call :meth:`export_to_onnx` after fitting** — an ONNX graph
        exported before fitting bakes in the all-zero sentinel buffers and will
        produce constant-zero scores regardless of the input.

        Args:
            dataloader: Yields ``(feats, labels, ...)`` batches where ``labels == 1``
                        marks positive (wake-word) samples.
            model: The :class:`BaseWakeModel` this head belongs to. When given,
                batches hold waveforms (or cached features) from
                :func:`~ww_trainer.dataset.collate_fn` and are featurized by the
                model, padded frames excluded.

        Raises:
            ImportError: If ``scikit-learn`` is not installed.
            ValueError: If no positive-class samples are found in *dataloader*.
        """
        try:
            from sklearn.svm import OneClassSVM
        except ImportError as exc:
            raise ImportError(
                "scikit-learn is required for fit_ocsvm(). "
                "Install with: pip install ww_trainer[ocsvm]"
            ) from exc

        self.eval()
        embeds = []
        with torch.no_grad():
            for batch in dataloader:
                feats, labels = batch[0], batch[1]
                lengths = None
                if model is not None:
                    feats, lengths = model.features(feats, batch.lengths)
                pos = (labels == 1).to(feats.device)
                if pos.any():
                    pos_lengths = None if lengths is None else lengths.to(feats.device)[pos]
                    embeds.append(self.embed(feats[pos].to(self.device), pos_lengths).cpu())

        if not embeds:
            raise ValueError("No positive samples found in dataloader — cannot fit OCSVM.")

        X = torch.cat(embeds, dim=0).numpy()
        svm = OneClassSVM(
            nu=self._nu, kernel=self._kernel, gamma=self._gamma,
            degree=int(self._degree_val.item()), coef0=float(self._coef0_val.item()),
        )
        svm.fit(X)

        self._sv_vectors = torch.tensor(svm.support_vectors_, dtype=torch.float32).to(self.device)
        self._sv_weights = torch.tensor(svm.dual_coef_[0], dtype=torch.float32).to(self.device)
        self._rho = torch.tensor([svm.offset_[0]], dtype=torch.float32).to(self.device)
        # svm._gamma holds the actual float (resolves "scale"/"auto" from training data)
        self._gamma_val = torch.tensor(float(svm._gamma), dtype=torch.float32).to(self.device)
        self._degree_val = torch.tensor(float(svm.degree), dtype=torch.float32).to(self.device)
        self._coef0_val = torch.tensor(float(svm.coef0), dtype=torch.float32).to(self.device)
        logger.info(
            "OCSVMHead fitted: %d support vectors, kernel=%s, gamma=%.6f.",
            self._sv_vectors.shape[0], self._kernel, svm._gamma,
        )


class CnnClassifierHead(ClassifierHead):

    def __init__(self, sample_rate: int = 16000,
                 conv_dim: int = 256,
                 linear_dim: int = 128,
                 kernel_size: int = 3,
                 stride: int = 1,
                 device: str = "auto",
                 input_size=None) -> None:
        super().__init__(sample_rate=sample_rate, device=device, input_size=input_size)
        self.conv = nn.Sequential(
            nn.Conv1d(self.input_size, conv_dim, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2),
            nn.ReLU(),
            nn.Conv1d(conv_dim, conv_dim, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc1 = nn.Linear(conv_dim, linear_dim)
        self.fc2 = nn.Linear(linear_dim, 1)

    def forward(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.fc2(self.embed(feats, lengths)).squeeze(-1)

    def embed(self, feats: WavInput, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.conv[:-1](feats.transpose(1, 2))  # [B, T, F] -> [B, C, T']
        conv_out = masked_mean(x, time_mask(lengths, feats.shape[1], x.shape[-1], x.device), dim=-1)
        return F.relu(self.fc1(conv_out))


class GruClassifierHead(ClassifierHead):

    def __init__(self,
                 hidden_dim: int = 128,
                 linear_dim: int = 128,
                 dropout=0.0,
                 bidirectional=False,
                 gru_n_layers=1,
                 sample_rate: int = 16000,
                 device: str = "auto",
                 input_size=None) -> None:
        super().__init__(sample_rate=sample_rate, device=device, input_size=input_size)
        self.gru = nn.GRU(input_size=self.input_size,
                          hidden_size=hidden_dim,
                          num_layers=gru_n_layers,
                          dropout=dropout if gru_n_layers > 1 else 0.0,
                          bidirectional=bidirectional,
                          batch_first=True)
        self.fc1 = nn.Linear(hidden_dim * (2 if bidirectional else 1), linear_dim)
        self.fc2 = nn.Linear(linear_dim, 1)

    def _ensure_correct_shape(self, feats: torch.Tensor) -> torch.Tensor:
        """
        Auto-detect if input is [B, F, T] instead of [B, T, F]
        and transpose if necessary. Handles edge cases safely.
        """
        if feats.ndim != 3:
            raise ValueError(f"Expected 3D tensor [B, T, F], got shape {feats.shape}")

        B, D1, D2 = feats.shape
        # Heuristic: whichever matches input_size is feature dim
        if D1 == self.input_size and D2 == self.input_size:
            raise ValueError(
                f"Ambiguous feature shape {feats.shape}; cannot determine time vs feature dim "
                f"when both equal input_size={self.input_size}. Pass [B, T, F] explicitly."
            )
        if D1 == self.input_size and D2 != self.input_size:
            return feats.transpose(1, 2)
        return feats  # already correct

    def _pooled(self, feats: torch.Tensor, lengths: Optional[torch.Tensor]) -> torch.Tensor:
        """GRU outputs mean-pooled over real frames.

        With *lengths*, padded frames never enter the recurrence (so the
        backward direction of a bidirectional GRU starts at each row's last
        real frame) and are excluded from the mean.
        """
        feats = self._ensure_correct_shape(feats)
        if lengths is None:
            out, _ = self.gru(feats)
            return out.mean(dim=1)
        T = feats.shape[1]
        steps = frames_for_samples(lengths, T, T).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(feats, steps, batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
        return masked_mean(out, time_mask(steps, T, T, out.device))

    def forward(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = F.relu(self.fc1(self._pooled(feats, lengths)))
        return self.fc2(h).squeeze(-1)

    def embed(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        return F.relu(self.fc1(self._pooled(feats, lengths)))

    def export_streaming_onnx(self, out: str, window: int = 50,
                              metadata: dict = None) -> None:
        """Export a *stateful* streaming version of this head to ONNX.

        Unlike the batch head (which re-runs the GRU over the whole feature
        window every call), the streaming head carries the GRU hidden state and
        a sliding window of GRU outputs as explicit ONNX inputs/outputs, so each
        chunk costs O(chunk) regardless of history — the always-on / MCU path.

        The exported graph is a single-frame step (so it has no dynamic axes and
        is trivially traceable); the runtime feeds feature frames one at a time::

            (feat_frame [1, 1, F], h_in [1, 1, H], out_window [1, window, H])
              -> (logit [1], h_out [1, 1, H], out_window_next [1, window, H])

        The GRU recurrence is implemented with explicit matmul/sigmoid/tanh
        (not the ONNX ``GRU`` op) because onnxruntime's ``GRU`` mishandles a
        non-zero initial hidden state vs PyTorch (``linear_before_reset``), which
        breaks state carry. The explicit form is bit-exact with the batch head.

        Args:
            out: Output ``.onnx`` path.
            window: Number of GRU-output frames to mean-pool (match the training
                clip length in frames for parity with the batch model).
            metadata: Optional metadata dict embedded in the ONNX.
        """
        if self.gru.bidirectional:
            raise ValueError("Streaming export requires a unidirectional (causal) GRU.")
        if self.gru.num_layers != 1:
            raise ValueError("Streaming export currently supports gru_n_layers=1.")
        self.eval()
        stream = _GruStreamingHead(self, window).eval()
        H = self.gru.hidden_size
        F_dim = self.input_size
        example = (torch.zeros(1, 1, F_dim), torch.randn(1, 1, H), torch.randn(1, window, H))

        # Parity guard: frame-by-frame streaming must match the batch head.
        feats = torch.randn(1, window, F_dim)
        with torch.no_grad():
            ref = self.forward(feats)
            h = torch.zeros(1, 1, H)
            ow = torch.zeros(1, window, H)
            for t in range(window):
                logit, h, ow = stream(feats[:, t:t + 1, :], h, ow)
        if not torch.allclose(ref, logit, atol=1e-3):
            raise RuntimeError(
                f"Streaming export parity check failed: batch={float(ref):.5f} "
                f"stream={float(logit):.5f}")

        torch.onnx.export(
            stream, example, out,
            input_names=["feat_frame", "h_in", "out_window"],
            output_names=["logit", "h_out", "out_window_next"],
            opset_version=18,
            dynamo=False,
        )
        embed_onnx_metadata(out, {"stream_window": str(window), "hidden_dim": str(H),
                                  **(metadata or {})})
        logger.info("Exported streaming head to %s (window=%d, parity OK)", out, window)


class BiGruClassifierHead(GruClassifierHead):
    """Bidirectional GRU head: :class:`GruClassifierHead` with ``bidirectional=True``.

    Sees each clip in both directions, so it scores whole windows
    (:class:`~ww_trainer.inference.OnnxWakeWordInferencer`) and has no
    stateful streaming export.
    """

    def __init__(self,
                 hidden_dim: int = 128,
                 linear_dim: int = 128,
                 dropout=0.0,
                 gru_n_layers=1,
                 sample_rate: int = 16000,
                 device: str = "auto",
                 input_size=None) -> None:
        super().__init__(hidden_dim=hidden_dim, linear_dim=linear_dim, dropout=dropout,
                         bidirectional=True, gru_n_layers=gru_n_layers,
                         sample_rate=sample_rate, device=device, input_size=input_size)


class _GruStreamingHead(nn.Module):
    """Stateful single-layer GRU head for ONNX streaming export.

    Carries the GRU hidden state plus a sliding window of GRU outputs. The GRU
    recurrence is unrolled with explicit ops (PyTorch convention) so the export
    is bit-exact across state carry. Not used at training time.
    """

    def __init__(self, head: "GruClassifierHead", window: int) -> None:
        super().__init__()
        g = head.gru
        self.Wih = nn.Parameter(g.weight_ih_l0.detach().clone())
        self.Whh = nn.Parameter(g.weight_hh_l0.detach().clone())
        self.bih = nn.Parameter(g.bias_ih_l0.detach().clone())
        self.bhh = nn.Parameter(g.bias_hh_l0.detach().clone())
        self.fc1 = head.fc1
        self.fc2 = head.fc2
        self.window = window

    def forward(self, feat_chunk: torch.Tensor, h_in: torch.Tensor,
                out_window: torch.Tensor):
        h = h_in[0]                                   # [1, H]
        gi_all = feat_chunk[0] @ self.Wih.t() + self.bih   # [T, 3H]
        outs = []
        for t in range(feat_chunk.shape[1]):
            gh = h @ self.Whh.t() + self.bhh
            i_r, i_z, i_n = gi_all[t:t + 1].chunk(3, 1)
            h_r, h_z, h_n = gh.chunk(3, 1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            n = torch.tanh(i_n + r * h_n)
            h = (1 - z) * n + z * h
            outs.append(h)
        o = torch.stack(outs, 1)                      # [1, T, H]
        w = torch.cat([out_window, o], 1)[:, -self.window:, :]
        logit = self.fc2(F.relu(self.fc1(w.mean(1)))).squeeze(-1)
        return logit, h.unsqueeze(0), w


# ---------------------- BC-ResNet classifier head ----------------------


class _ConvBNReLU(nn.Module):
    """Conv2d block with optional SubSpectralNorm/BatchNorm and activation.

    Ported from Qualcomm AI Research's BC-ResNet (Interspeech 2021).
    """

    def __init__(
        self,
        in_plane: int,
        out_plane: int,
        idx: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        groups: int = 1,
        use_dilation: bool = False,
        activation: bool = True,
        swish: bool = False,
        bn: bool = True,
        ssn: bool = False,
        ssn_groups: int = 5,
    ) -> None:
        super().__init__()
        from ww_trainer.subspectralnorm import SubSpectralNorm

        if isinstance(kernel_size, int):
            padding = kernel_size // 2
        else:
            padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        dilation = (idx + 1, 1) if use_dilation else 1
        if use_dilation:
            if isinstance(kernel_size, int):
                padding = (dilation[0] * (kernel_size // 2), kernel_size // 2)
            else:
                padding = (dilation[0] * (kernel_size[0] // 2), kernel_size[1] // 2)

        layers: list[nn.Module] = [
            nn.Conv2d(
                in_plane, out_plane, kernel_size,
                stride=stride, padding=padding,
                dilation=dilation, groups=groups, bias=False,
            )
        ]

        if bn:
            if ssn:
                layers.append(SubSpectralNorm(out_plane, spec_groups=ssn_groups))
            else:
                layers.append(nn.BatchNorm2d(out_plane))

        if activation:
            layers.append(nn.SiLU(inplace=True) if swish else nn.ReLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.block(x)


class _BCResBlock(nn.Module):
    """Broadcasted Residual block with 2D and 1D pathways.

    The 2D pathway processes frequency-temporal features while the 1D pathway
    operates on temporally-pooled features, broadcasting back to add 2D detail.
    """

    def __init__(self, in_plane: int, out_plane: int, idx: int,
                 stride: tuple[int, int] = (1, 1),
                 ssn_groups: int = 5) -> None:
        super().__init__()
        self.transition_block = in_plane != out_plane

        # --- 2D pathway (f2) ---
        f2_layers: list[nn.Module] = []
        if self.transition_block:
            f2_layers.append(
                _ConvBNReLU(in_plane, out_plane, idx, kernel_size=1)
            )
        f2_layers.append(
            _ConvBNReLU(
                out_plane, out_plane, idx,
                kernel_size=(3, 1), stride=stride,
                groups=out_plane, activation=False, ssn=True,
                ssn_groups=ssn_groups,
            )
        )
        self.f2 = nn.Sequential(*f2_layers)

        # --- 1D pathway (f1) ---
        self.f1 = nn.Sequential(
            _ConvBNReLU(
                out_plane, out_plane, idx,
                kernel_size=(1, 3), groups=out_plane,
                use_dilation=True, swish=True,
            ),
            _ConvBNReLU(out_plane, out_plane, idx, kernel_size=1),
            nn.Dropout2d(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with broadcasted residual connection."""
        shortcut = x
        x = self.f2(x)
        aux_2d = x
        x = x.mean(dim=2, keepdim=True)  # [B, C, 1, W] — pool frequency
        x = self.f1(x)               # 1D pathway
        x = x + aux_2d               # broadcast back to 2D
        if not self.transition_block:
            x = x + shortcut
        return F.relu(x, inplace=True)


def _bc_block_stage(
    num_layers: int,
    last_channel: int,
    cur_channel: int,
    idx: int,
    use_stride: bool,
    ssn_groups: int = 5,
) -> nn.ModuleList:
    """Build a stage of BCResBlocks."""
    channels = [last_channel] + [cur_channel] * num_layers
    stage = nn.ModuleList()
    for i in range(num_layers):
        stride = (2, 1) if use_stride and i == 0 else (1, 1)
        stage.append(_BCResBlock(channels[i], channels[i + 1], idx, stride,
                                 ssn_groups=ssn_groups))
    return stage


def _largest_divisor(n: int, max_val: int = 16) -> int:
    """Return the largest divisor of *n* that is ≤ *max_val*, minimum 1."""
    for d in range(min(n, max_val), 0, -1):
        if n % d == 0:
            return d
    return 1


class BCResNetHead(ClassifierHead):
    """BC-ResNet classifier head for wake word detection on mel-spectrogram features.

    Ported from Qualcomm AI Research's BC-ResNet (Kim et al., Interspeech 2021).
    Expects input features of shape ``[B, T, F]`` (e.g. from MfccExtractor or
    FilterbankExtractor).  Internally reshapes to ``[B, 1, F, T]`` for 2D
    convolutions, then outputs a single binary logit per sample.

    The ``tau`` parameter controls model width:

    ======  ===========  ==============
    tau     base_c       Approx params
    ======  ===========  ==============
    1       8            ~6 K
    1.5     12           ~12 K
    2       16           ~20 K
    3       24           ~43 K
    6       48           ~160 K
    8       64           ~280 K
    ======  ===========  ==============

    Args:
        input_size: Feature dimension F (number of mel bins, e.g. 40).
        tau: Width multiplier (1, 1.5, 2, 3, 6, 8). Default 8.
        sample_rate: Audio sample rate (metadata only).
        device: Device placement.
    """

    def __init__(
        self,
        input_size: int = 40,
        tau: float = 8,
        sample_rate: int = 16000,
        device: str = "auto",
    ) -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        self.tau = tau
        base_c = int(tau * 8)

        self.n = [2, 2, 4, 4]  # layers per stage
        c = [
            base_c * 2,           # head output channels
            base_c,               # stage 0
            int(base_c * 1.5),    # stage 1
            base_c * 2,           # stage 2
            int(base_c * 2.5),    # stage 3
            base_c * 4,           # classifier hidden
        ]
        self.s = [1, 2]  # stages that use stride

        # --- Head ---
        self.cnn_head = nn.Sequential(
            nn.Conv2d(1, c[0], kernel_size=5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(c[0]),
            nn.ReLU(inplace=True),
        )

        # --- Body: 4 stages of BCResBlocks ---
        # Track frequency dimension through strides to compute valid SSN groups.
        # Head: stride (2,1) on freq with kernel=5, padding=2
        freq = (input_size + 2 * 2 - 5) // 2 + 1  # after head conv

        self.bc_blocks = nn.ModuleList()
        for i, num_layers in enumerate(self.n):
            use_stride = i in self.s
            last_c = c[0] if i == 0 else c[i]
            # SSN is applied AFTER the strided conv, so compute post-stride freq.
            # Conv kernel=(3,1), padding=(1,0), stride=(2,1) if use_stride.
            if use_stride:
                freq_after_stride = (freq + 2 * 1 - 3) // 2 + 1
            else:
                freq_after_stride = freq  # stride=1 with padding=1 preserves
            ssn_g = _largest_divisor(freq_after_stride, max_val=16)
            self.bc_blocks.append(
                _bc_block_stage(num_layers, last_c, c[i + 1], i, use_stride,
                                ssn_groups=ssn_g)
            )
            if use_stride:
                freq = freq_after_stride

        # --- Classifier (binary: 1 logit) ---
        # Adaptive freq kernel: original uses 5, but clamp to final freq dim
        cls_freq_k = min(5, freq)
        self._classifier = nn.Sequential(
            nn.Conv2d(c[-2], c[-2], kernel_size=(cls_freq_k, 5),
                      groups=c[-2], padding=(0, 2), bias=False),
            nn.Conv2d(c[-2], c[-1], kernel_size=1, bias=False),
            nn.BatchNorm2d(c[-1]),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(c[-1], 1, kernel_size=1),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """Classify mel-spectrogram features.

        Args:
            feats: ``[B, T, F]`` mel-spectrogram features.

        Returns:
            ``[B]`` raw logits (apply sigmoid for probability).
        """
        # [B, T, F] → [B, 1, F, T]  (channel=1, freq=F, time=T)
        x = feats.transpose(1, 2).unsqueeze(1)
        x = self.cnn_head(x)
        for i, num_layers in enumerate(self.n):
            for j in range(num_layers):
                x = self.bc_blocks[i][j](x)
        x = self._classifier(x)
        return x.squeeze(-1).squeeze(-1).squeeze(-1)

    def embed(self, feats: torch.Tensor) -> torch.Tensor:
        """Extract embeddings from penultimate layer.

        Args:
            feats: ``[B, T, F]`` mel-spectrogram features.

        Returns:
            ``[B, C]`` embedding vectors.
        """
        x = feats.transpose(1, 2).unsqueeze(1)
        x = self.cnn_head(x)
        for i, num_layers in enumerate(self.n):
            for j in range(num_layers):
                x = self.bc_blocks[i][j](x)
        # Run through classifier up to (but not including) final conv
        for layer in list(self._classifier.children())[:-1]:
            x = layer(x)
        return x.flatten(1)


# ---------------------- Attention pooling ----------------------


class AttentionPooling(nn.Module):
    """Multi-head self-attention pooling over the time dimension.

    Replaces naive mean-pooling with a learned weighted sum.  Can be
    inserted into any classifier head that pools ``[B, T, F]`` → ``[B, F]``.

    Args:
        dim: Feature dimension (F).
        n_heads: Number of attention heads.
        dropout: Attention dropout rate.
    """

    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, dim))

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pool ``[B, T, F]`` → ``[B, F]`` via attention; ``True`` in *key_padding_mask* marks padding."""
        q = self.query.expand(x.size(0), -1, -1)
        out, _ = self.attn(q, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        return out.squeeze(1)


# ---------------------- TC-ResNet head ----------------------


class _TCResBlock(nn.Module):
    """Temporal convolution residual block (Choi et al. 2019)."""

    def __init__(self, in_c: int, out_c: int, kernel_size: int = 9,
                 dilation: int = 1) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_c, out_c, kernel_size, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, kernel_size, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.shortcut = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class TCResNetHead(ClassifierHead):
    """TC-ResNet classifier head (Choi et al., Interspeech 2019).

    Purely 1D temporal convolutions with residual connections.
    Operates on ``[B, T, F]`` features transposed to ``[B, F, T]``.

    ``variant=8`` → 3 blocks (TC-ResNet8), ``variant=14`` → 6 blocks (TC-ResNet14).

    Args:
        input_size: Feature dimension F.
        variant: 8 or 14 (number of weight layers).
        channels: Channel width for residual blocks.
        kernel_size: Temporal kernel size.
        sample_rate: Metadata only.
        device: Device placement.
    """

    def __init__(self, input_size: int = 40, variant: int = 8,
                 channels: int = 64, kernel_size: int = 9,
                 sample_rate: int = 16000, device: str = "auto") -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        assert variant in (8, 14), "variant must be 8 or 14"
        n_blocks = 3 if variant == 8 else 6
        layers: list[nn.Module] = [_TCResBlock(input_size, channels, kernel_size)]
        for _ in range(n_blocks - 1):
            layers.append(_TCResBlock(channels, channels, kernel_size))
        self.blocks = nn.Sequential(*layers)
        self.fc = nn.Linear(channels, 1)

    def forward(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.fc(self.embed(feats, lengths)).squeeze(-1)

    def embed(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.blocks(feats.transpose(1, 2))  # [B, C, T]
        return masked_mean(x, time_mask(lengths, feats.shape[1], x.shape[-1], x.device), dim=-1)


# ---------------------- DS-CNN head ----------------------


class _DSConvBlock(nn.Module):
    """Depthwise-separable 2D convolution block (Zhang et al. 2017)."""

    def __init__(self, in_c: int, out_c: int, kernel: tuple[int, int] = (3, 3),
                 stride: tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        pad = (kernel[0] // 2, kernel[1] // 2)
        self.dw = nn.Conv2d(in_c, in_c, kernel, stride=stride, padding=pad, groups=in_c, bias=False)
        self.bn1 = nn.BatchNorm2d(in_c)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.dw(x)))
        return F.relu(self.bn2(self.pw(x)))


class DSCNNHead(ClassifierHead):
    """DS-CNN classifier head (Zhang et al., "Hello Edge", 2017).

    Depthwise-separable 2D CNN for keyword spotting on spectrograms.
    The ARM/Google benchmark standard for microcontroller KWS.
    Expects ``[B, T, F]`` mel features.

    Sizes: ``"S"`` ~20K params, ``"M"`` ~80K, ``"L"`` ~250K.

    Args:
        input_size: Feature dimension F (mel bins).
        size: ``"S"``, ``"M"``, or ``"L"``.
        sample_rate: Metadata only.
        device: Device placement.
    """

    _CONFIGS = {
        "S": {"channels": [64, 64, 64, 64], "first_c": 64},
        "M": {"channels": [64, 64, 64, 64, 64], "first_c": 64},
        "L": {"channels": [128, 128, 128, 128, 128, 128], "first_c": 128},
    }

    def __init__(self, input_size: int = 40, size: str = "M",
                 sample_rate: int = 16000, device: str = "auto") -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        cfg = self._CONFIGS[size]
        first_c = cfg["first_c"]
        channels = cfg["channels"]

        self.first_conv = nn.Sequential(
            nn.Conv2d(1, first_c, (3, 3), stride=(2, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(first_c),
            nn.ReLU(inplace=True),
        )
        blocks: list[nn.Module] = []
        in_c = first_c
        for out_c in channels:
            blocks.append(_DSConvBlock(in_c, out_c))
            in_c = out_c
        self.ds_blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_c, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = feats.transpose(1, 2).unsqueeze(1)  # [B, 1, F, T]
        x = self.first_conv(x)
        x = self.ds_blocks(x)
        x = self.pool(x).flatten(1)
        return self.fc(x).squeeze(-1)

    def embed(self, feats: torch.Tensor) -> torch.Tensor:
        x = feats.transpose(1, 2).unsqueeze(1)
        x = self.first_conv(x)
        x = self.ds_blocks(x)
        return self.pool(x).flatten(1)


# ---------------------- MatchboxNet head ----------------------


class _TCSConvBlock(nn.Module):
    """Time-channel separable convolution block (Majumdar & Ginsburg 2020).

    1D depthwise (temporal) → pointwise → BatchNorm → ReLU, with residual.
    """

    def __init__(self, channels: int, kernel_size: int = 11,
                 n_sub: int = 1, dilation: int = 1) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(n_sub):
            pad = (kernel_size - 1) * dilation // 2
            layers.extend([
                nn.Conv1d(channels, channels, kernel_size, padding=pad,
                          dilation=dilation, groups=channels, bias=False),
                nn.Conv1d(channels, channels, 1, bias=False),
                nn.BatchNorm1d(channels),
                nn.ReLU(inplace=True),
            ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + x


class MatchboxNetHead(ClassifierHead):
    """MatchboxNet classifier head (Majumdar & Ginsburg, NVIDIA 2020).

    1D time-channel separable convolutions with residual connections.
    Architecture: ``MatchboxNet-B×R×C`` where B=blocks, R=sub-blocks, C=channels.

    Sizes (parameters with 40 input features):

    ======  ====  ====  =======  ===========
    size     B     R     C       ~Params
    ======  ====  ====  =======  ===========
    3×1×64   3    1     64       ~52K
    3×2×64   3    2     64       ~67K
    6×2×64   6    2     64       ~98K
    ======  ====  ====  =======  ===========

    Args:
        input_size: Feature dimension F.
        B: Number of blocks.
        R: Sub-blocks per block.
        C: Channel width.
        kernel_sizes: Kernel size per block, cycled (the paper uses 13, 15, 17).
        sample_rate: Metadata only.
        device: Device placement.
    """

    def __init__(self, input_size: int = 40, B: int = 3, R: int = 2,
                 C: int = 64, kernel_sizes: tuple[int, ...] = (11, 13, 15),
                 sample_rate: int = 16000, device: str = "auto") -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        self.prologue = nn.Sequential(
            nn.Conv1d(input_size, C, 11, padding=5, bias=False),
            nn.BatchNorm1d(C),
            nn.ReLU(inplace=True),
        )
        blocks: list[nn.Module] = []
        for i in range(B):
            ks = kernel_sizes[i % len(kernel_sizes)]
            blocks.append(_TCSConvBlock(C, kernel_size=ks, n_sub=R))
        self.blocks = nn.Sequential(*blocks)
        self.epilogue = nn.Sequential(
            nn.Conv1d(C, C * 2, 1, bias=False),
            nn.BatchNorm1d(C * 2),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(C * 2, 1)

    def forward(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.fc(self.embed(feats, lengths)).squeeze(-1)

    def embed(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.epilogue(self.blocks(self.prologue(feats.transpose(1, 2))))  # [B, 2C, T]
        return masked_mean(x, time_mask(lengths, feats.shape[1], x.shape[-1], x.device), dim=-1)


# ---------------------- Res15 head ----------------------


class _Res15Block(nn.Module):
    """Dilated residual block (Tang & Lin 2018)."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation,
                               dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation,
                               dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class Res15Head(ClassifierHead):
    """Res15 classifier head (Tang & Lin, ICASSP 2018).

    1-D variant of the paper's res15, which uses 2-D 3x3 convolutions.
    6 residual blocks with dilations [1, 2, 4, 8, 16, 32].

    Args:
        input_size: Feature dimension F.
        channels: Hidden channel width.
        sample_rate: Metadata only.
        device: Device placement.
    """

    def __init__(self, input_size: int = 40, channels: int = 45,
                 sample_rate: int = 16000, device: str = "auto") -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        self.stem = nn.Sequential(
            nn.Conv1d(input_size, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[
            _Res15Block(channels, dilation=2 ** i) for i in range(6)
        ])
        self.fc = nn.Linear(channels, 1)

    def forward(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.fc(self.embed(feats, lengths)).squeeze(-1)

    def embed(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.blocks(self.stem(feats.transpose(1, 2)))  # [B, C, T]
        return masked_mean(x, time_mask(lengths, feats.shape[1], x.shape[-1], x.device), dim=-1)


# ---------------------- KWT (Keyword Transformer) head ----------------------


class KWTHead(ClassifierHead):
    """Reduced variant of the Keyword Transformer (Berg et al. 2021).

    Vision Transformer adapted for spectrograms: patches along time,
    positional embedding, transformer encoder, CLS token for classification.

    Args:
        input_size: Feature dimension F (mel bins).
        patch_len: Number of time frames per patch.
        d_model: Transformer embedding dimension.
        n_heads: Number of attention heads.
        n_layers: Number of transformer encoder layers.
        dim_ff: Feed-forward hidden dimension.
        dropout: Dropout rate.
        sample_rate: Metadata only.
        device: Device placement.
    """

    def __init__(self, input_size: int = 40, patch_len: int = 5,
                 d_model: int = 64, n_heads: int = 4, n_layers: int = 4,
                 dim_ff: int = 128, dropout: float = 0.1,
                 sample_rate: int = 16000, device: str = "auto") -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        self.patch_len = patch_len
        patch_dim = input_size * patch_len
        self.patch_proj = nn.Linear(patch_dim, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        # max 200 patches + 1 CLS
        self.pos_embed = nn.Parameter(torch.randn(1, 201, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, 1)

    def _patchify(self, feats: torch.Tensor) -> torch.Tensor:
        """``[B, T, F]`` → ``[B, N_patches, patch_dim]``."""
        B, T, F = feats.shape
        # Truncate to multiple of patch_len
        n_patches = T // self.patch_len
        feats = feats[:, :n_patches * self.patch_len, :]
        return feats.reshape(B, n_patches, F * self.patch_len)

    def forward(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.fc(self.embed(feats, lengths)).squeeze(-1)

    def embed(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self._patchify(feats)                   # [B, N, patch_dim]
        x = self.patch_proj(x)                       # [B, N, d_model]
        B, N, _ = x.shape
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)              # [B, N+1, d_model]
        x = x + self.pos_embed[:, :N + 1, :]
        mask = time_mask(lengths, feats.shape[1], N, x.device)
        pad = None if mask is None else torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool, device=x.device), ~mask], dim=1)
        x = self.encoder(x, src_key_padding_mask=pad)
        return self.norm(x[:, 0])                   # CLS token


# ---------------------- Conformer head ----------------------


class _ConformerBlock(nn.Module):
    """Single Conformer block: FFN → MHSA → Conv → FFN (Gulati et al. 2020)."""

    def __init__(self, d_model: int, n_heads: int, conv_kernel: int = 31,
                 dim_ff: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        # Half-step FFN
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, dim_ff),
            nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        # Self-attention
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        # Convolution module
        self.norm_conv = nn.LayerNorm(d_model)
        pad = (conv_kernel - 1) // 2
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, 1),
            nn.GLU(dim=1),
            nn.Conv1d(d_model, d_model, conv_kernel, padding=pad, groups=d_model),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, 1),
            nn.Dropout(dropout),
        )
        # Half-step FFN
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, dim_ff),
            nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        xn = self.norm_attn(x)
        x = x + self.attn(xn, xn, xn, key_padding_mask=key_padding_mask, need_weights=False)[0]
        xn = self.norm_conv(x).transpose(1, 2)
        x = x + self.conv(xn).transpose(1, 2)
        x = x + 0.5 * self.ffn2(x)
        return self.norm_out(x)


class ConformerHead(ClassifierHead):
    """Conformer classifier head (Gulati et al. 2020).

    Convolution-augmented transformer combining self-attention with
    depthwise convolutions. Dominates ASR; increasingly used for KWS.

    Args:
        input_size: Feature dimension F.
        d_model: Conformer hidden dimension.
        n_heads: Attention heads.
        n_layers: Number of Conformer blocks.
        conv_kernel: Convolution kernel size in each block.
        dim_ff: Feed-forward hidden dimension.
        dropout: Dropout rate.
        sample_rate: Metadata only.
        device: Device placement.
    """

    def __init__(self, input_size: int = 40, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 4, conv_kernel: int = 15,
                 dim_ff: int = 128, dropout: float = 0.1,
                 sample_rate: int = 16000, device: str = "auto") -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        self.proj = nn.Linear(input_size, d_model)
        self.blocks = nn.Sequential(*[
            _ConformerBlock(d_model, n_heads, conv_kernel, dim_ff, dropout)
            for _ in range(n_layers)
        ])
        self.pool = AttentionPooling(d_model, n_heads=n_heads)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.fc(self.embed(feats, lengths)).squeeze(-1)

    def embed(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = time_mask(lengths, feats.shape[1], feats.shape[1], feats.device)
        pad = None if mask is None else ~mask
        x = self.proj(feats)       # [B, T, d_model]
        for block in self.blocks:
            x = block(x, pad)
        return self.pool(x, pad)   # [B, d_model]


# ---------------------- CRNN head ----------------------


class _MixConvGroup(nn.Module):
    """Single channel group with depthwise + pointwise convolutions."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, groups=channels, bias=False),
            nn.Conv1d(channels, channels, 1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.block(x)


class _MixConvBlock(nn.Module):
    """Mixed depthwise convolution block with variable kernel sizes per channel group.

    Splits input channels into groups, applies different temporal kernels per group,
    concatenates, then adds a residual connection.
    """

    def __init__(self, channels: int, kernel_groups: list[list[int]]) -> None:
        super().__init__()
        n_groups = len(kernel_groups)
        self.group_size = channels // n_groups
        self.n_groups = n_groups
        # Handle remainder channels: add to last group
        self._last_group_extra = channels - self.group_size * n_groups

        self.groups = nn.ModuleList()
        for i, kernels in enumerate(kernel_groups):
            g_channels = self.group_size + (self._last_group_extra if i == n_groups - 1 else 0)
            # For each group, use the first kernel in the list
            k = kernels[0] if kernels else 3
            self.groups.append(_MixConvGroup(g_channels, k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with mixed kernel groups + residual."""
        residual = x
        splits = []
        pos = 0
        for i, group in enumerate(self.groups):
            g_channels = self.group_size + (self._last_group_extra if i == self.n_groups - 1 else 0)
            splits.append(group(x[:, pos:pos + g_channels, :]))
            pos += g_channels
        out = torch.cat(splits, dim=1)
        return F.relu(out + residual, inplace=True)


class MixConvHead(ClassifierHead):
    """MixConv classifier head with mixed depthwise convolutions.

    Inspired by micro-wake-word's MixedNet which uses variable kernel sizes
    per channel group for efficient multi-scale temporal feature extraction.

    Each block splits channels into N groups and applies different temporal
    kernels per group (e.g., [3], [5,7], [9,13]), enabling multi-scale
    pattern capture without depth overhead.

    Args:
        input_size: Feature dimension F.
        n_blocks: Number of MixConv blocks (default 3).
        filters: Channel width (default 64).
        kernel_groups: Kernel sizes per channel group
            (default ``[[3], [5, 7], [9, 13]]``).
        sample_rate: Metadata only.
        device: Device placement.
    """

    def __init__(
        self,
        input_size: int = 40,
        n_blocks: int = 3,
        filters: int = 64,
        kernel_groups: Optional[list[list[int]]] = None,
        sample_rate: int = 16000,
        device: str = "auto",
    ) -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        if kernel_groups is None:
            kernel_groups = [[3], [5, 7], [9, 13]]

        self.stem = nn.Sequential(
            nn.Conv1d(input_size, filters, 3, padding=1, bias=False),
            nn.BatchNorm1d(filters),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[
            _MixConvBlock(filters, kernel_groups) for _ in range(n_blocks)
        ])
        self.fc = nn.Linear(filters, 1)

    def forward(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Classify features.

        Args:
            feats: ``[B, T, F]`` feature tensor.
            lengths: Optional ``[B]`` real frame count of each row.

        Returns:
            ``[B]`` raw logits.
        """
        return self.fc(self.embed(feats, lengths)).squeeze(-1)

    def embed(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Extract embeddings from penultimate layer.

        Args:
            feats: ``[B, T, F]`` feature tensor.
            lengths: Optional ``[B]`` real frame count of each row.

        Returns:
            ``[B, filters]`` embedding vectors.
        """
        x = self.blocks(self.stem(feats.transpose(1, 2)))  # [B, C, T]
        return masked_mean(x, time_mask(lengths, feats.shape[1], x.shape[-1], x.device), dim=-1)


class CRNNHead(ClassifierHead):
    """CRNN (CNN + RNN) classifier head.

    2D CNN frontend extracts local patterns from spectrograms, then
    a GRU processes the temporal sequence. Common in production KWS.

    Args:
        input_size: Feature dimension F (mel bins).
        conv_channels: CNN channel width.
        gru_hidden: GRU hidden size.
        gru_layers: Number of GRU layers.
        dropout: Dropout rate.
        sample_rate: Metadata only.
        device: Device placement.
    """

    def __init__(self, input_size: int = 40, conv_channels: int = 32,
                 gru_hidden: int = 64, gru_layers: int = 1,
                 dropout: float = 0.1,
                 sample_rate: int = 16000, device: str = "auto") -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, conv_channels, (3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(conv_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(conv_channels, conv_channels * 2, (3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(conv_channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
        )
        rnn_input = conv_channels * 2 * (input_size // 4)
        self.gru = nn.GRU(rnn_input, gru_hidden, num_layers=gru_layers,
                          batch_first=True, dropout=dropout if gru_layers > 1 else 0.0)
        self.fc = nn.Linear(gru_hidden, 1)

    def forward(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.fc(self.embed(feats, lengths)).squeeze(-1)

    def embed(self, feats: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = feats.transpose(1, 2).unsqueeze(1)  # [B, 1, F, T]
        x = self.cnn(x)                         # [B, C, F', T]
        B, C, Fp, T = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * Fp)  # [B, T, C*F']
        out, _ = self.gru(x)
        return masked_mean(out, time_mask(lengths, feats.shape[1], T, out.device))


class EfficientNetHead(ClassifierHead):
    """EfficientNet-B0 classifier head applied to 2-D log-mel spectrograms.

    Treats the feature sequence ``[B, T, F]`` as a single-channel image
    ``[B, 1, F, T]`` and applies EfficientNet-B0 with an adapted classifier.
    No pre-trained weights are used — trained from scratch on the wake-word task.

    Requires ``torchvision``::

        pip install torchvision

    Args:
        input_size: Number of mel bins (frequency axis), e.g. 40 or 80.
        dropout: Dropout before the final linear layer.
        sample_rate: Metadata only.
        device: Device placement.
    """

    def __init__(
        self,
        input_size: int = 40,
        dropout: float = 0.2,
        sample_rate: int = 16000,
        device: str = "auto",
    ) -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        try:
            from torchvision.models import efficientnet_b0
        except ImportError:
            raise ImportError("Install torchvision for EfficientNetHead: pip install torchvision")
        import torch.nn as nn
        backbone = efficientnet_b0(weights=None)
        # Replace first conv to accept 1-channel input instead of 3
        backbone.features[0][0] = nn.Conv2d(
            1, 32, kernel_size=3, stride=2, padding=1, bias=False
        )
        # Remove the original classifier; we add our own binary head
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, 1),
        )
        self.net = backbone

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        # feats: [B, T, F]
        x = feats.transpose(1, 2).unsqueeze(1)  # [B, 1, F, T]
        return self.net(x).squeeze(-1)           # [B]

    def embed(self, feats: torch.Tensor) -> torch.Tensor:
        x = feats.transpose(1, 2).unsqueeze(1)
        # Pool features before the classifier head
        x = self.net.features(x)
        x = self.net.avgpool(x)
        return x.flatten(1)




# ---------------------- ConvAttention head ----------------------


class ConvAttentionHead(ClassifierHead):
    """1D-convolution + self-attention classifier head.

    Adapted from ``livekit/livekit-wakeword`` (Apache-2.0), where this head
    runs over a frozen Google-speech + openWakeWord embedding front-end.
    Its accuracy is not measured by this project.
    The original implementation assumes a fixed ``(T=16, F=96)``
    embedding shape and applies ``LayerNorm([layer_dim, n_timesteps])``; we
    relax that to ``LayerNorm(layer_dim)`` over the channel axis so the head
    works with any time length and exports to ONNX with a dynamic ``T_features``
    axis (matches the rest of ``ww-trainer``).

    Pipeline: ``Conv1d(F→D, k=3) → (Conv1d(D→D, k=3))^n_blocks →
    MultiheadAttention(D, n_heads) + residual + LayerNorm → mean-pool(T) →
    Linear(D, 1)``.

    Args:
        input_size: Feature dimension ``F`` (e.g. mel bins or embedding dim).
        layer_dim: Internal channel width ``D``.
        n_blocks: Number of additional Conv1d blocks after the projection.
        n_heads: Self-attention heads. Auto-clipped to a divisor of ``layer_dim``.
        dropout: Dropout after attention.
        sample_rate: Metadata only.
        device: Device placement.
    """

    def __init__(self, input_size: int = 96, layer_dim: int = 32,
                 n_blocks: int = 1, n_heads: int = 4, dropout: float = 0.0,
                 sample_rate: int = 16000, device: str = "auto") -> None:
        super().__init__(input_size=input_size, sample_rate=sample_rate, device=device)
        self.layer_dim = layer_dim
        # Conv stack: project F → D, then n_blocks of D → D.
        conv: list[nn.Module] = [
            nn.Conv1d(input_size, layer_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(n_blocks):
            conv += [
                nn.Conv1d(layer_dim, layer_dim, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
            ]
        self.conv = nn.Sequential(*conv)
        self.conv_norm = nn.LayerNorm(layer_dim)
        heads = min(n_heads, layer_dim)
        while heads > 1 and layer_dim % heads != 0:
            heads -= 1
        self.n_heads = heads
        self.attention = nn.MultiheadAttention(
            embed_dim=layer_dim, num_heads=heads,
            dropout=dropout, batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(layer_dim)
        self.fc = nn.Linear(layer_dim, 1)

    def _trunk(self, feats: torch.Tensor) -> torch.Tensor:
        """``[B, T, F]`` → ``[B, D]`` (mean-pooled, post-attention)."""
        # Conv1d expects [B, F, T].
        x = feats.transpose(1, 2)
        x = self.conv(x)
        # Back to [B, T, D] for LayerNorm/Attention.
        x = x.transpose(1, 2)
        x = self.conv_norm(x)
        attn_out, _ = self.attention(x, x, x, need_weights=False)
        x = self.attn_norm(x + attn_out)
        return x.mean(dim=1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.fc(self._trunk(feats)).squeeze(-1)

    def embed(self, feats: torch.Tensor) -> torch.Tensor:
        return self._trunk(feats)
