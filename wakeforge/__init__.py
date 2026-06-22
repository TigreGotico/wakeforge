"""wakeforge: Full training and research suite for wake words.

All exported to ONNX — from MFCC on microcontrollers to HuBERT on servers.
"""
from wakeforge.version import __version__

# --- Feature Extractors ---
from wakeforge.feats import (
    BaseExtractor,
    OnnxFeatureExtractor,
    MfccExtractor,
    FilterbankExtractor,
    SincNetExtractor,
    GammatoneExtractor,
    DeltaExtractor,
    LEAFExtractor,
    PLPExtractor,
    PNCCExtractor,
    CQTExtractor,
    VoiceActivityExtractor,
    PitchExtractor,
    MultiResolutionExtractor,
    SNRAwareExtractor,
    SlidingFeatureCacheTensor,
    MarkovTransitionExtractor,
    HMMStateExtractor,
    OnnxTextExtractor,
)

# --- Classifier Heads ---
from wakeforge.model import (
    ClassifierHead,
    BaseWakeModel,
    FfnClassifierHead,
    CnnClassifierHead,
    GruClassifierHead,
    BCResNetHead,
    TCResNetHead,
    DSCNNHead,
    MatchboxNetHead,
    Res15Head,
    KWTHead,
    ConformerHead,
    CRNNHead,
    AttentionPooling,
    ConvAttentionHead,
)

# --- Losses ---
from wakeforge.loss import (
    LossManager,
    FocalLoss,
    LabelSmoothingBCE,
    ArcFaceLoss,
    CenterLoss,
    NTXentLoss,
    SupConLoss,
    ProxyNCALoss,
    MultiSimilarityLoss,
    ContrastiveLoss,
    LiftedStructureLoss,
    AngularLoss,
    SoftTripletLoss,
    CN2Plus1PairLoss,
    RobustProtoDiversityLoss,
)

# --- Inference ---
from wakeforge.inference import OnnxWakeWordInferencer, OnnxStreamingWakeWord

# --- Dataset ---
from wakeforge.dataset import AudioDataset, collate_fn

# --- Tiers ---
from wakeforge.tiers import HARDWARE_TIERS, TierConfig

# --- PhonMatchNet text encoder + cross-attention head ---
from wakeforge.phonmatch import (
    IPA_VOCAB,
    ARPABET_TO_IPA,
    PHONEME_VOCAB,   # alias for IPA_VOCAB — backward compat
    VOCAB_SIZE,
    ipa_to_ids,
    arpabet_to_ids,
    phonemes_to_ids,  # alias for arpabet_to_ids — backward compat
    PhonMatchTextEncoder,
    PhonMatchHead,
)

# --- Distillation ---
from wakeforge.distill import CnnLstmExtractor, KnowledgeDistillationTrainer

# --- Metrics ---
from wakeforge.metrics import (
    DetectionReport,
    compute_eer,
    compute_far_frr,
    find_optimal_threshold,
    det_curve,
    area_under_det,
    classification_report,
)

# --- Checkpoint helpers ---
from wakeforge.checkpoint import (
    save_checkpoint,
    average_checkpoints,
    select_best_checkpoints,
)

# --- Factory ---
from wakeforge.factory import (
    create_model, EXTRACTOR_REGISTRY, HEAD_REGISTRY,
    register_extractor, register_head,
)

# --- Evaluation ---
from wakeforge.evaluation import evaluate_model, evaluate_detection, log_metrics_csv

# --- Quantization ---
from wakeforge.quantize import quantize_onnx, quantize_model_pair, QuantizationReport

# --- Reproducibility ---
from wakeforge.reproducibility import set_seed, get_seed_info

# --- Augmentation ---
from wakeforge.augment import (
    AugmentationPipeline,
    AudioTransform,
    MixBackground,
    ApplyReverb,
    PitchShift,
    SpeedPerturb,
    GaussianNoise,
    VolumePerturb,
    TimeShift,
    SpecAugment,
    Normalize,
)
