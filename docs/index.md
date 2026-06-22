# wakeforge Documentation

Training and research suite for wake-word detection — from microcontrollers
to GPU servers. Every component exports to ONNX; production inference
requires only `onnxruntime` and `numpy`.

Version: `0.4.0a1` — `wakeforge/version.py`

---

## Start here

| Document | For… |
|---|---|
| [learning_path.md](learning_path.md) | The **zero-to-hero curriculum** — staged path from first model to research surface, with literature anchors |
| [faq.md](faq.md) | Topic-ordered Q&A — 15 sections, jump to the one matching your task |
| [getting_started/quickstart.md](getting_started/quickstart.md) | One command, one ONNX pair |
| [getting_started/requirements.md](getting_started/requirements.md) | Disk, bandwidth, RAM, and time budget per quickstart preset |
| [../examples/README.md](../examples/README.md) | 43 runnable examples |

---

## Guides — how to do a thing

| Document | Covers |
|---|---|
| [guides/datasets.md](guides/datasets.md) | `AudioDataset`, CSV format, augmentation folders, label convention |
| [guides/training.md](guides/training.md) | Full CLI, losses, augmentation, hard-negative mining, infinite training, VC backends |
| [guides/evaluation.md](guides/evaluation.md) | Latency, RTF, FA/hour estimation, threshold tuning |
| [guides/inference.md](guides/inference.md) | Single, batch, and streaming inference (PyTorch and ONNX) |
| [guides/export.md](guides/export.md) | ONNX export, quantization, metadata embedding |
| [guides/embedded.md](guides/embedded.md) | ESP32 / MCU tiers, `SizeAwareLoss`, micro genetic search, C header |
| [guides/search.md](guides/search.md) | Optuna, Grid, Random, Genetic, Two-Stage — strategies and parameter tables |
| [guides/distillation.md](guides/distillation.md) | Knowledge distillation workflow |
| [guides/recipes.md](guides/recipes.md) | End-to-end recipes per use case |
| [guides/notebooks.md](guides/notebooks.md) | Notebook curriculum, hardware-tier decision tree |

---

## Reference — exhaustive component lists

| Document | Covers |
|---|---|
| [reference/extractors.md](reference/extractors.md) | All featurizers (MFCC, SincNet, LEAF, HuBERT-ONNX, Markov, HMM, …) |
| [reference/classifiers.md](reference/classifiers.md) | All classifier heads (FFN, GRU, BC-ResNet, KWT, OCSVM, …) |
| [reference/losses.md](reference/losses.md) | All loss functions including RPPL component breakdown |
| [reference/enrichment.md](reference/enrichment.md) | VAD, Pitch, SNRAware, MultiResolution, Delta wrappers |
| [reference/phonmatch.md](reference/phonmatch.md) | PhonMatchNet — IPA phoneme-conditioned heads |
| [reference/api.md](reference/api.md) | Every public class and method with `file:line` citations |

---

## Research

| Document | Covers |
|---|---|
| [research/rppl.md](research/rppl.md) | Robust Prototype Diversity Loss — formulation, EMA, ablations |
| [research/tinyhubert.md](research/tinyhubert.md) | TinyHuBERT distillation design |
| [research/references.md](research/references.md) | Bibliography |

---

## Internals — contributor docs

| Document | Covers |
|---|---|
| [internals/architecture.md](internals/architecture.md) | System design: abstractions, data flow, ONNX pipeline, sliding cache |
| [internals/known_issues.md](internals/known_issues.md) | Currently open issues and ONNX-export constraints |
| [../TODO.md](../TODO.md) | Open feature backlog |

---

## Key classes — quick lookup

| Name | Module | Source |
|---|---|---|
| `train_from_wakeword` | `quickstart` | `quickstart.py:231` |
| `QuickstartConfig`, `QuickstartResult` | `quickstart` | `quickstart.py:23,71` |
| `WakeWordTrainer` | `trainer` | `trainer.py` |
| `BaseWakeModel` | `model` | `model.py` |
| `AudioDataset` | `dataset` | `dataset.py` |
| `LossManager` | `loss` | `loss.py` |
| `RobustProtoDiversityLoss` | `loss` | `loss.py:282` |
| `OnnxWakeWordInferencer` | `inference` | `inference.py` |
| `SlidingFeatureCacheTensor` | `feats` | `feats.py:27` |
| `run_sweep` / `run_grid_search` / `run_random_search` | `sweep` | `sweep.py:91,299,374` |
| `run_genetic_search` / `run_two_stage_genetic_search` | `sweep` | `sweep.py:744,1029` |
| `infinite_training_loop`, `StoppingGoal` | `infinite_loop` | `infinite_loop.py` |
| `load_vc_backend` | `vc_helpers` | `vc_helpers.py` |

---

## Modules at a glance

| Module | Purpose |
|---|---|
| `wakeforge.feats` | Feature extractors and `SlidingFeatureCacheTensor` |
| `wakeforge.model` | Classifier heads and `BaseWakeModel` |
| `wakeforge.loss` | Loss functions via `LossManager` |
| `wakeforge.sweep` | Hyperparameter search (Optuna / Grid / Random / Genetic) |
| `wakeforge.quickstart` | String → ONNX in one call |
| `wakeforge.trainer` + `wakeforge.loop` | Training driver and per-epoch loop |
| `wakeforge.dataset` + `wakeforge.cache` + `wakeforge.mining` | Data loading, feature cache, hard-negative mining |
| `wakeforge.inference` | PyTorch-free inference |
| `wakeforge.benchmark` | Latency and RTF measurement |
| `wakeforge.tiers` | Hardware tier presets |
| `wakeforge.datagen` | Synthetic dataset generation |
| `wakeforge.export_c` | C-header export for ESP32 FFN models |
| `wakeforge.calibration` | Platt scaling |
| `wakeforge.qat` | Quantization-aware training |
| `wakeforge.ddp` | Multi-GPU (DDP) |
| `wakeforge.visualization` | PCA, t-SNE, UMAP, ROC/PR/DET, RPPL dashboard |
| `wakeforge.evaluation` | `compute_fitness_score`, `compute_readiness` |
| `wakeforge.checkpoint` | Save / load / average checkpoints |
| `wakeforge.infinite_loop` | Goal-based open-ended training |
| `wakeforge.vc_helpers` | voiceclonnx VC delegation |
| `wakeforge.env` | `.env` loader |

---

## External

- GitHub: <https://github.com/TigreGotico/wakeforge>
- Pre-exported MFCC ONNX: <https://huggingface.co/TigreGotico/mfcc-onnx>
- Funded by NGI0 Commons Fund / NLnet
