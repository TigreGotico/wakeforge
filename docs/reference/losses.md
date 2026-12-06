# Loss Functions

All losses are managed by `LossManager` — `ww_trainer/loss.py:1243`. Multiple losses can be weighted and combined; the manager handles triplet mining, embedding extraction, and dispatch.

Each section below follows the same shape:

- **Intuition** — what the loss is trying to do in plain terms.
- **Theory** — the formula and the key reference.
- **Config** — the dict you pass to `LossManager`.
- **When to use / When NOT to use** — practical guidance.

For background on the two big families:

- **Classification losses** operate on the model's scalar logit and shape the *decision boundary*. They answer "is this wake or not?".
- **Metric / contrastive losses** operate on the model's embedding vector and shape the *geometry of the representation*. They answer "are these two clips the same word?". A well-shaped embedding space makes downstream hard-negative mining and few-shot adaptation easier.

A typical wake-word recipe combines one classification loss with one metric loss — the classifier sharpens the boundary, the metric loss keeps the embedding from collapsing.

**Not-wake is an open class.** Wake-word training has one closed class (the wake word) and one open one: every other sound — speech, music, television, kitchens. There is no reason for the open class to be compact, and pulling it together spends the embedding's capacity on a structure that does not exist in the data. So every metric loss here pulls only **wake/wake** pairs together. Wake/not-wake pairs are pushed apart, and not-wake/not-wake pairs are left alone. The losses affected are:
- contrastive, lifted structure, angular, pair, NT-Xent, SupCon and multi-similarity, whose anchors are wake clips;
- center loss, whose centers are for keyword classes only.

OC-Softmax is built on the same idea. Classification losses (BCE, focal, ArcFace, Proxy-NCA, HALO) still score both classes, since they draw a boundary rather than a cluster.

Full references are in [`../research/references.md`](../research/references.md).

**Learned parameters train with the model.** ArcFace's class weights, the centers of center loss, Proxy-NCA's proxies, HALO's centroids and temperature, and OC-Softmax's wake direction are passed to the optimizer beside the model's parameters. They are not yet saved in checkpoints, so a resumed run starts them again from their initial values.

---

## Overview

| Loss | Class | Line | Input Type | Category |
|------|-------|------|-----------|----------|
| BCE | `nn.BCEWithLogitsLoss` | (PyTorch built-in) | logits, labels | Classification |
| Focal | `FocalLoss` | `loss.py:528` | logits, labels | Classification |
| LabelSmoothing | `LabelSmoothingBCE` | `loss.py:576` | logits, labels | Classification |
| Triplet | `nn.TripletMarginLoss` | (PyTorch built-in) | anchor, pos, neg | Metric |
| SoftTriplet | `SoftTripletLoss` | `loss.py:117` | anchor, pos, neg | Metric |
| Pair | `nn.MarginRankingLoss` | (PyTorch built-in) | dist_ap, dist_an | Metric |
| CN2+1Pair | `CN2Plus1PairLoss` | `loss.py:44` | anchor, pos, negatives | Metric |
| Contrastive | `ContrastiveLoss` | `loss.py:157` | embeds, labels | Metric |
| LiftedStructure | `LiftedStructureLoss` | `loss.py:203` | embeds, labels | Metric |
| OC-Softmax | `OCSoftmaxLoss` | `loss.py:1036` | embeds, labels | One-class (learnable) |
| Angular | `AngularLoss` | `loss.py:245` | embeds, labels | Metric |
| ArcFace | `ArcFaceLoss` | `loss.py:608` | embeds, labels | Metric (learnable) |
| Center | `CenterLoss` | `loss.py:667` | embeds, labels | Metric (learnable) |
| NTXent | `NTXentLoss` | `loss.py:706` | embeds, labels | Contrastive |
| SupCon | `SupConLoss` | `loss.py:756` | embeds, labels | Contrastive |
| ProxyNCA | `ProxyNCALoss` | `loss.py:805` | embeds, labels | Metric (learnable) |
| MultiSimilarity | `MultiSimilarityLoss` | `loss.py:851` | embeds, labels | Metric |
| MACR | `MarginAwareContrastiveLoss` | `loss.py:1130` | embeds, labels, logits | Contrastive |
| HALO | `HALOLoss` | `loss.py:915` | embeds, labels | Classification |
| SizeAware | `SizeAwareLoss` | `loss.py:1074` | logits, labels, model | MCU-regularizer |
| RPPL | `RobustProtoDiversityLoss` | `loss.py:298` | logits, labels, embeds | Composite |

---

## Classification Losses

These act on the scalar logit and directly minimise classification error.

### BCE (Binary Cross-Entropy)

**Intuition.** The textbook "is it wake or not?" loss. For each clip, the model outputs a probability; BCE penalises the gap between that probability and the true {0, 1} label. Symmetric — positive and negative errors are weighted equally.

**Theory.** `L = -[y log σ(z) + (1-y) log(1-σ(z))]`, applied through `BCEWithLogitsLoss` for numerical stability (log-sum-exp trick on the logits rather than calling `sigmoid` first). Equivalent to maximum-likelihood under a Bernoulli model.

**Config:** `{"name": "bce", "weight": 1.0}`

**When to use:** Always include as a baseline. Most other recipes benefit from BCE as a stabiliser — it provides a steady gradient on the actual classification objective while metric losses shape the embedding.

**Negative-weight schedule.** With `LossManager(neg_weight_schedule="linear" | "cosine", max_neg_weight=W)`, each not-wake clip's BCE term is multiplied by a weight that ramps from 1 to `W` over training (openWakeWord's technique). False activations get more expensive as training goes on.

**When NOT to use:** With severe class imbalance and *no other weighting* — BCE alone will collapse onto "always predict negative". Reach for Focal, the negative-weight schedule, or RPPL in that case. Don't remove it entirely from combos unless you have a strong replacement.

---

### FocalLoss — `loss.py:528`

**Intuition.** Standard BCE wastes gradient on easy examples. Once the model is confident-and-correct on the millions of obvious non-wake clips, those gradients add noise without improving the decision boundary. Focal loss multiplies BCE by `(1 - p_t)^γ` — a confident-correct prediction (p_t close to 1) gets its loss almost zeroed out, while a misclassified hard example keeps full weight. The `alpha` term separately re-weights the positive class to counter prior imbalance.

**Theory.** `FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)` (Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017. ArXiv <https://arxiv.org/abs/1708.02002>). At `γ=0` reduces to weighted BCE. `α` in this implementation defaults to 0.90 (positive-class up-weight). This is a project default. The paper found `α=0.25` best with `γ=2` for dense object detection (p. 5). That value down-weights the positive class.

**Status:** `wakeforge`'s own implementation of the published loss, applied to binary KWS; the paper's own results are on dense object detection, not audio, and are not reproduced here.

**Config:** `{"name": "focal", "weight": 1.0, "alpha": 0.90, "gamma": 2.0}`

**When to use:** Severe class imbalance (>10:1 negative:positive); when the loss curve plateaus despite the model still missing rare hard cases; when you cannot afford explicit hard-negative mining.

**When NOT to use:** Balanced datasets — focal then just slows learning. Very high `γ > 3` makes training spiky and unstable. If you already mine hard negatives every epoch, Focal's hard-example focus becomes redundant.

---

### LabelSmoothingBCE — `loss.py:576`

**Intuition.** Hard labels {0, 1} push the model to drive logits to ±∞ to minimise loss, even when the data doesn't justify that certainty. Soft labels (e.g. {0.03, 0.97}) cap the gradient: once the model is "smoothing-confident", it stops sharpening. Result: better-calibrated probabilities and less overconfident wake triggers on weird audio.

**Theory.** `y_smooth = y · (1 - s) + (1 - y) · s`; standard BCE on the smoothed target, so the targets are `{s, 1 - s}`. Label smoothing comes from ImageNet classification (Szegedy et al., 2016, "Rethinking the Inception Architecture"). The paper mixes the label with a uniform distribution with weight `ε`. For two classes, `s = ε/2`. The default `s = 0.03` is a project default. The paper uses `ε = 0.1`.

**Config:** `{"name": "label_smoothing_bce", "weight": 1.0, "smoothing": 0.03}`

**When to use:** When the model overfits to training labels, produces overconfident scores, or shows poor probability calibration in deployment. Good default replacement for plain BCE when production logging shows P(wake)=0.999 on borderline clips.

**When NOT to use:** When labels are very clean and you want maximum logit separation (e.g. for a downstream threshold sweep). When combined with strong margin losses (ArcFace etc.) that already cap confidence — double smoothing slows convergence.

---

## Triplet / Pair Metric Losses

These act on embeddings and require *positive* and *negative* examples per anchor. `LossManager` handles mining via `sample_triplets()` / `sample_semihard_triplets()` from `ww_trainer/utils.py`.

The shared intuition: pull same-class embeddings together, push different-class embeddings apart, but only by a *margin* — once a triplet is "comfortably correct", contribute zero gradient. This concentrates training on the hard cases at the boundary, which is exactly where errors happen.

### Triplet — PyTorch `nn.TripletMarginLoss`

**Intuition.** Pick an anchor wake clip, one other wake clip (positive), one non-wake clip (negative). Penalise the model whenever the anchor is closer to the negative than the positive by less than `margin`. Geometrically, you carve a margin-sized buffer around every positive pair.

**Theory.** `L = max(0, d(a, p) - d(a, n) + margin)` (Schroff et al., *FaceNet*, CVPR 2015. ArXiv <https://arxiv.org/abs/1503.03832>). Mining matters: random triplets are usually trivially correct and yield no gradient. "Semi-hard" mining picks negatives that are inside the margin but still further than the positive — the region that in the paper's own results gave stable learning.

**Status:** `wakeforge`'s own implementation of the published margin loss and mining strategy, applied to binary KWS; the paper's own results are on face verification, not audio, and are not reproduced here.

**Config:** `{"name": "triplet", "weight": 0.5, "margin": 1.0}` (mining set at `LossManager` init: `mining_type="semihard"` or `"hard"`).

**When to use:** When you want explicit control over the margin and have batches large enough (≥ 16) for mining to find valid triplets. Useful for few-shot or open-set scenarios where you may later add new wake words.

**When NOT to use:** Very small batches (< 8) — too few valid triplets, gradient becomes noisy. Use SupCon or contrastive losses instead, which use all batch pairs.

---

### SoftTripletLoss — `loss.py:117`

**Intuition.** The hard hinge `max(0, ·)` of standard triplet has a discontinuity: a triplet that is "just satisfied" produces zero gradient even if it could easily be improved. The soft variant replaces the hinge with `softplus`, giving a smooth gradient everywhere.

**Theory.** `L = log(1 + exp(d(a, p) - d(a, n)))` — softplus of the triplet violation, no explicit margin. Equivalent to a logistic ranking loss over `d(a, n) - d(a, p)`.

**Config:** `{"name": "soft_triplet", "weight": 0.5}`

**When to use:** When hard triplet plateaus too early or the loss curve goes flat with many "satisfied" triplets but mediocre test accuracy. Smoother gradients help small batches.

**When NOT to use:** Same batch size limits as standard triplet. When you actually *want* the model to ignore already-correct triplets (e.g. very large batches with mining that finds many valid hard negatives) — the hard hinge is preferable.

---

### Pair (`nn.MarginRankingLoss`)

**Intuition.** Like triplet but you don't need a fixed anchor — just supply a positive-pair distance and a negative-pair distance and ask "is the positive closer by at least `margin`?". Easier to mine because you don't need three correlated examples.

**Theory.** `L = max(0, d_ap - d_an + margin)` evaluated on hard-mined pairs (`get_hard_pair_distances`). Mathematically the same hinge as triplet — the difference is *what gets sampled* upstream.

**Config:** `{"name": "pair", "weight": 0.5, "margin": 1.0}`

**When to use:** As a simpler, sturdier alternative to triplet when triplet mining is fragile. Common in speaker-verification style pipelines.

**When NOT to use:** When you genuinely need anchor-relative structure (e.g. specific wake clip as a reference). Pair loss treats all positives symmetrically.

---

### CN2Plus1PairLoss — `loss.py:44`

**Intuition.** Most pair/triplet losses only worry about pulling positives together and pushing one negative away. CN₂⁺¹ also pushes *negatives apart from each other* — preventing the model from collapsing all non-wake clips onto a single point. For wake-word detection that matters: if "TV chatter" and "fridge hum" embed to the same vector, your model has no headroom to learn fine-grained NWW structure.

**Theory.** (C_N,2 + 1)-pair loss (López-Espejo, Tan, Jensen, `A Novel Loss Function and Training Strategy for Noise-Robust Keyword Spotting`, IEEE/ACM TASLP 29, 2254-2266, 2021. <https://doi.org/10.1109/TASLP.2021.3092567>). This implementation computes `softplus(D_ap − (Σ D_an + mean D_nn) / N + (N − 1) · d_max / 2 + margin)` on L2-normalised embeddings. `D` is a squared distance, `N` is the number of negatives, and `D_nn` covers all `C(N, 2)` negative-negative pairs. `d_max` sets a constant offset in the softplus argument.

**Config:** `{"name": "cn2pair", "weight": 0.5, "d_max": 2.0, "margin": 0.0}`

**When to use:** When inspecting embeddings (e.g. PCA in MLflow) shows negatives collapsed into one cluster; when the NWW pool is acoustically diverse (music + speech + noise) and you want the embedding to reflect that.

**When NOT to use:** Tiny batches (< 3 negatives) — there are no negative-negative pairs to regularise. Computationally heavier than triplet (`O(N²)` negative distances).

---

## Batch Contrastive Losses

These use *all* pairs in the batch — no explicit mining needed. Cheaper in code complexity, often better in practice.

### ContrastiveLoss — `loss.py:157`

**Intuition.** The original metric-learning loss. Two wake clips? Pull them together. A wake clip and a not-wake clip? Push them apart, but only up to `margin` — past that, leave them alone (no need to push to infinity). Two not-wake clips are left alone.

**Theory.** `L_pos = d(i, j)²` for wake/wake pairs, `L_neg = max(0, margin - d(i, j))²` for different-label pairs (Hadsell et al., CVPR 2006, "Dimensionality Reduction by Learning an Invariant Mapping"). The squared form gives smoother gradients than absolute distance.

**Config:** `{"name": "contrastive", "weight": 0.5, "margin": 1.0}`

**When to use:** A simple baseline for metric learning. Works at any batch size that contains both classes.

**When NOT to use:** When SupCon or NTXent are options — by construction they use log-sum-exp over all negatives rather than a per-pair hinge, so they use more of the batch's signal per step; whether that translates to better wake-word accuracy is not measured by this project.

---

### LiftedStructureLoss — `loss.py:203`

**Intuition.** Contrastive loss only considers one pair at a time. Lifted Structure considers *all* negatives per positive pair simultaneously via log-sum-exp — the gradient knows about the hardest negative for each positive, automatically.

**Theory.** For each wake/wake pair (i, j): `J_ij = log( Σ_{k∈N_i} exp(margin − D_ik) + Σ_{l∈N_j} exp(margin − D_jl) ) + D_ij`, and `L = 1/(2|P|) Σ max(0, J_ij)²` (Song et al., CVPR 2016, "Deep Metric Learning via Lifted Structured Feature Embedding"). One log-sum-exp spans both clips' negatives, and acts as a smooth max over them.

**Config:** `{"name": "lse", "weight": 0.5, "margin": 1.0}`

**When to use:** Medium batches (16–64) when you want richer gradient signal than contrastive without paying the mining cost of triplet.

**When NOT to use:** Very large batches — log-sum-exp can overflow without careful temperature scaling. Very small batches with few positives provide insufficient signal.

---

### AngularLoss — `loss.py:245`

**Intuition.** Cosine similarity, not Euclidean distance, often matches how voice embeddings actually behave — scale doesn't matter, direction does. Angular loss enforces a margin in *cosine similarity* between positive and negative pairs.

**Theory.** A hinge `max(0, cos(a, n) − cos(a, p) + margin)` on semi-hard mined triplets with wake anchors: zero once the positive is more similar than the negative by `margin`. Margin is in cosine units, typically 0.3–0.5. This is a cosine triplet loss; the angle-at-the-negative construction of Wang et al. (ICCV 2017, "Deep Metric Learning with Angular Loss") is not what is implemented.

**Config:** `{"name": "angular", "weight": 0.5, "margin": 0.5}`

**When to use:** Speaker-verification-style tasks; when embeddings are L2-normalised and you want the geometry to live on the unit sphere.

**When NOT to use:** If the model does not L2-normalise its embeddings — angular constraints become meaningless on unnormalised vectors.

---

### NTXentLoss — `loss.py:706`

**Intuition.** Each wake clip's other wake clips are its "positives", everyone else is a negative. A temperature-scaled cross-entropy then sharpens the contrast. Used heavily in self-supervised pretraining (SimCLR).

**Theory.** `L_i = -log( exp(s_i,j / τ) / Σ_k exp(s_i,k / τ) )` for positive pair (i, j) (Chen et al., *SimCLR*, ICML 2020. ArXiv <https://arxiv.org/abs/2002.05709>). Temperature `τ` controls how sharply hard negatives dominate.

**Status:** `wakeforge`'s own implementation of the published loss, applied to a supervised binary-label setting rather than the paper's self-supervised one; the paper's own results are not reproduced here.

**Config:** `{"name": "ntxent", "weight": 0.5, "temperature": 0.07}`. 0.07 is a project default.

**When to use:** Large batches (32+); when you have data augmentation generating positive pairs cheaply; when you want a strong "spread everything apart" pressure.

**When NOT to use:** Small batches — too few negatives, signal collapses. Temperature is finicky: too low → embeddings collapse, too high → no gradient. Start at 0.07 and only change if metrics demand it.

---

### SupConLoss — `loss.py:756`

**Intuition.** SimCLR but supervised: instead of "augmented views of me are my positives", *all same-class samples in the batch* are positives. For binary KWS this means "all wake clips in the batch attract each other and repel every not-wake clip"; only wake clips anchor, so the not-wake clips are not pulled into a cluster of their own.

**Theory.** Supervised Contrastive Loss (Khosla et al., NeurIPS 2020. ArXiv <https://arxiv.org/abs/2004.11362>). Generalises NTXent to multiple positives per anchor. The source paper reports more stable training than triplet loss on its own benchmarks; that comparison is not reproduced by this project for wake-word data.

**Config:** `{"name": "supcon", "weight": 0.5, "temperature": 0.07}`. 0.07 is a project default. The paper uses `τ = 0.1`.

**When to use:** Default "good metric loss" — pair with BCE and you have a strong baseline. Works at any batch size ≥ 4 with both classes present.

**When NOT to use:** True self-supervised pretraining without labels (use NTXent instead). When you specifically want anchor-relative structure (use triplet).

---

### MultiSimilarityLoss — `loss.py:851`

**Intuition.** Pair-based losses depend heavily on which pairs you sample. MS-Loss removes the mining knob: it weights every pair according to three similarity criteria (self-similarity, positive-relative, negative-relative) and computes a weighted log-sum-exp over hard positives and hard negatives separately. Effectively self-mining.

**Theory.** Multi-Similarity Loss (Wang et al., CVPR 2019, "Multi-Similarity Loss with General Pair Weighting"). For each wake anchor, pairs are mined with margin `ε`, then `1/α · log(1 + Σ_P exp(−α(S − λ))) + 1/β · log(1 + Σ_N exp(β(S − λ)))`. `α` controls positive-pair pulling strength, `β` negative-pair pushing strength, and `λ` (`base`) is the similarity threshold. The `1 +` makes each term a soft hinge that goes to zero once pairs sit on the right side of `λ`.

**Config:** `{"name": "multi_similarity", "weight": 0.5, "alpha": 2.0, "beta": 50.0, "base": 0.5, "epsilon": 0.1}`. `base = 0.5` is a project default. The paper uses `λ = 1`.

**When to use:** When you want strong metric-learning behaviour without tuning triplet mining; when batches are 32+ and contain many pair candidates.

**When NOT to use:** Very small batches — the mining criteria find nothing useful. The three hyperparameters interact non-trivially; start from defaults.

---

### MarginAwareContrastiveLoss (MACR) — `loss.py:1130`

**Intuition.** SupCon pulls every non-wake clip toward every other non-wake clip. The non-wake class is speech, noise and music mixed together, so that pull bends the embedding space. MACR pulls only wake clips together. It pushes a wake clip away from a non-wake clip only when their cosine similarity is above a margin, and it pushes twice as hard when the non-wake clip is one the model already scores as wake.

**Theory.** Margin-Aware Contrastive Regularization (Zhang et al., Interspeech 2026, <https://www.isca-archive.org/interspeech_2026/zhang26ha_interspeech.html>). `L = mean(1 - z_i·z_p) + mean(w_n · max(0, z_i·z_n - m))` over wake anchors `i`, wake partners `p` and non-wake clips `n`, with `w_n = hard_weight` for hard negatives and 1 otherwise. A non-wake clip is hard when its detached wake probability is at least `hard_threshold`. The paper's pull term is a log-softmax over the other target-keyword samples; with a single wake word that term has no pull, so the cosine distance takes its place. The paper reports more than 40 % relative FRR reduction over cross-entropy at 0.5 to 0.2 FA/h on Speech Commands.

**Config:** `{"name": "macr", "weight": 0.5, "margin": 0.4, "hard_weight": 2.0, "hard_threshold": 0.5}` (the paper's values)

**When to use:** Beside BCE, when false accepts on similar-sounding speech are the problem. It adds nothing to the exported model.

**When NOT to use:** Batches with fewer than two wake clips give no pull term.

---

## Learnable Proxy / Center Losses

These keep *learnable parameters* (class centers or proxies) updated during training. Conceptually they cache "what does a wake embedding look like, on average" so you don't have to recompute it from a batch.

### ArcFaceLoss — `loss.py:608`

**Intuition.** Standard softmax classifiers separate classes by a flat hyperplane. ArcFace adds an *angular margin* — the wake class doesn't just need to win, it needs to win by a few degrees of angular separation on the unit sphere, which the source paper reports produces tighter, better-separated clusters on face-verification benchmarks and made it a widely adopted choice there.

**Theory.** `L = -log( exp(s · cos(θ_y + m)) / [exp(s · cos(θ_y + m)) + Σ exp(s · cos(θ_j))] )` (Deng et al., *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019. ArXiv <https://arxiv.org/abs/1801.07698>). `s` is a scale (logit temperature), `m` is the angular margin in radians (0.5 ≈ 28°). Class centers are learnable, one per class. Where `θ + m` would pass π, the target logit continues as `cos θ − m·sin m`, as in the reference implementation. The most misclassified clips therefore keep a gradient.

**Status:** `wakeforge`'s own implementation of the published loss, applied to binary KWS; the paper's face-verification results are not reproduced here.

**Config:** `{"name": "arcface", "weight": 0.5, "embed_dim": 128, "margin": 0.5, "scale": 30.0}`. `scale = 30` is a project default. The paper uses `s = 64`.

**When to use:** When you want maximum inter-class separation (verification-style tasks); when you plan to threshold cosine similarity at inference for a yes/no decision.

**When NOT to use:** Without L2-normalised embeddings — the angular interpretation breaks. If `embed_dim` doesn't match the model's embedding output, training raises at the first forward pass.

---

### CenterLoss — `loss.py:667`

**Intuition.** BCE/softmax shape inter-class separation but ignore intra-class variance. Center loss adds the missing piece: keep each sample close to its class's learnable center. Combined with a discriminative loss, you get tight clusters separated by clean boundaries.

**Theory.** `L_center = ½ Σ ||x_i - c_{y_i}||²` over keyword clips (Wen et al., ECCV 2016, "A Discriminative Feature Learning Approach for Deep Face Recognition"). Class 0 (not-wake) is open and has no center. The centers `c` are learnable parameters, trained by the optimizer with the model.

**Config:** `{"name": "center", "weight": 0.3, "embed_dim": 128, "num_classes": 2}`

**When to use:** Combine with BCE or ArcFace to reduce intra-class scatter. Cheap to compute; a regularising term, not a standalone objective.

**When NOT to use:** Alone — no inter-class push, so embeddings will just collapse to one point. Always pair with a discriminative loss.

---

### ProxyNCALoss — `loss.py:805`

**Intuition.** Triplet mining is fragile: many triplets are uninformative, mining heuristics differ, batch composition matters. Proxy-NCA sidesteps the problem by keeping one *learnable proxy* per class — each sample is compared to all class proxies via softmax. No per-batch mining; convergence is faster.

**Theory.** Each sample's loss is the NCA objective over class proxies: `L = -log( exp(-d(x, p_y)) / Σ exp(-d(x, p_j)) )` (Movshovitz-Attias et al., ICCV 2017, "No Fuss Distance Metric Learning using Proxies"). `scale` warms up the softmax temperature.

**Config:** `{"name": "proxy_nca", "weight": 0.5, "embed_dim": 128, "num_classes": 2, "scale": 8.0}`

**When to use:** When triplet mining is unreliable (small batches, imbalanced data); when you want fast, stable metric learning without mining knobs.

**When NOT to use:** When you need fine-grained intra-class structure — proxies tend to collapse each class to a single point, which is a feature for verification but a bug if you want to detect sub-modes of "wake" (different speakers, etc.).

---

### OCSoftmaxLoss — `loss.py:1036`

**Intuition.** Wake-word detection is one closed class against everything else. OC-Softmax learns a single direction for the wake word. Wake clips must lie within a tight angle of it, and every other clip must stay outside a wide one. Nothing asks the other clips to resemble each other, so an unseen kind of noise is rejected because it is not the wake word, not because it matches a learned "noise" center.

**Theory.** One-class softmax (Zhang, Jiang, Duan, IEEE Signal Processing Letters 2021, "One-class Learning Towards Synthetic Voice Spoofing Detection". ArXiv <https://arxiv.org/abs/2010.13995>): `L = (1/N) Σ softplus(α·margin)` over all `N` clips in the batch, with `margin = m_wake − cos` for a wake clip and `cos − m_other` for every other clip. `cos` is the cosine to the learned direction. The paper's defaults are `m_wake = 0.9`, `m_other = 0.2` and `α = 20`.

**Status:** `wakeforge`'s implementation of the published loss, with the wake word as the target class. The paper's spoofing results are not reproduced here, and its benefit on wake-word data is not measured by this project.

**Config:** `{"name": "oc_softmax", "weight": 0.5, "embed_dim": 128, "m_wake": 0.9, "m_other": 0.2, "alpha": 20.0}`

**When to use:** When false activations on sounds absent from training matter more than the last point of recall. Pair it with BCE.

**When NOT to use:** Multi-keyword models: it has one target direction.

---

### HALOLoss — `loss.py:915`

**Intuition.** Standard softmax classifies by linear similarity to a weight vector. HALO replaces that with *squared Euclidean distance to a learnable centroid*, and adds an extra "abstain" sink class at the origin. The pisoni.ai post expands the name as "Hyperspherical Alignment & Latent Optimization". The docstring at `loss.py:927` calls it "Hyperbolic Anchor Loss Optimization", a name neither cited source uses. The result: clips that look like nothing the model has seen get pushed toward "abstain" rather than classified with unwarranted confidence — a design goal for better calibration and out-of-distribution rejection, not a measured result on wakeforge's own data.

**Theory.** `p(y | x) ∝ exp(-||e - c_y||² / γ)` over `K+1` classes including an abstain centroid at the origin. Source: <https://github.com/4rtemi5/halo>, <https://pisoni.ai/posts/halo/> — a GitHub project and blog post, not a peer-reviewed paper. Optional self-distillation (`distill=True`) regularises with soft targets; learnable `γ` adapts the softmax temperature.

**Status:** `wakeforge`'s own implementation of the linked design; that source's own claims about calibration and out-of-distribution rejection are not independently reproduced here.

**Config:**

```python
{"name": "halo", "weight": 1.0,
 "emb_dims": 64,        # must match model.embed() output dim
 "num_classes": 2,
 "learn_gamma": True,
 "distill": True,
 "label_smoothing": 0.1}
```

**When to use:** As an alternative to BCE to compare on your own data, when rejection of non-wake-word audio matters (e.g. far-field deployments with arbitrary noise). This project does not measure its calibration or its rejection.

**When NOT to use:** When `emb_dims` doesn't match the model's embedding size — fails at first forward pass. When the model has no `embed()` method.

---

## Composite Loss

### RobustProtoDiversityLoss (RPPL) — `loss.py:298`

**Intuition.** No single loss handles all the failure modes of severely imbalanced binary KWS, so RPPL stacks five complementary objectives: BCE pins the boundary, a prototype-softmax shapes inter-class geometry, center loss tightens the wake cluster, hinge diversity stops confusable negatives from collapsing onto each other, and proto-ranked consistency forces augmented views to classify correctly. An EMA-smoothed wake prototype stabilises the small-batch noise inherent to 2–5 positives per batch.

**Theory.** See [`docs/research/rppl.md`](../research/rppl.md) for the full formulation, prior-work attribution, and the experiment spec (ablations + baselines + decision rules). In short: each component is a known idea (Prototypical Networks, center loss, spread-out regularisation, MeanTeacher-style consistency); the contribution is the recipe for binary fixed-keyword KWS.

**Engineering choices specific to this implementation:**

- **EMA wake prototype** (`proto_ema_alpha=0.05`): batch mean of 2–5 wake embeddings is too noisy as a center-loss target; the EMA stabilises within ~20 batches. Updated only in `model.train()` mode.
- **Hard-negative targeting** (`hard_div_threshold=0.1`): only spreads confusable negatives. If fewer than two negatives clear the threshold, the diversity term contributes 0 (no fallback to easy negatives).
- **Hinge diversity** (`div_margin=1.0`): pairs > `div_margin` apart in squared L2 produce zero gradient — bounded, unlike the earlier unbounded `-mean(distance)` form.
- **Proto-ranked consistency**: augmented view must classify correctly against the shared prototypes. Stricter than per-sample L2 invariance because representation collapse cannot satisfy it.
- **Warmup scheduling** (`warmup_epochs=5`): geometric terms ramp 0 → 1 so they don't train against random-epoch-0 prototypes.

**Components:**

| Term | Weight param | Description | Source |
|------|-------------|-------------|--------|
| BCE | `alpha` | Standard binary cross-entropy | — |
| Proto-softmax | `beta` | Classify against EMA wake prototype + NWW mean prototype | Snell et al. 2017 |
| Center loss | `delta` | Pull wake embeddings toward the wake prototype | Wen et al. 2016 |
| Hard-neg diversity | `gamma` | Spread confusable negatives apart (hinge form) | Related to Zhang et al. 2017 (spread-out) |
| Proto-ranked consistency | `eta` | Augmented view must classify correctly against shared prototypes | BYOL / MeanTeacher / SupCon |

**Full config:**

```python
{"name": "rppl", "weight": 1.0,
 "tau": 0.1,              # prototype similarity temperature
 "K_neg_proto": 0,        # 0/1 = single mean NWW prototype; >1 = cosine k-means
 "alpha": 1.0,            # BCE
 "beta": 1.0,             # proto-softmax
 "gamma": 0.5,            # diversity
 "delta": 0.1,            # center
 "eta": 0.5,              # consistency
 "warmup_epochs": 5,
 "proto_ema_alpha": 0.05,
 "hard_div_threshold": 0.1,
 "div_margin": 1.0,             # hinge margin (squared L2) for diversity
 "consistency_mode": "proto"}   # "proto" (proto-ranked CE) or "l2" (MSE ablation)
```

**MLflow metrics logged automatically when using RPPL:**

| Metric | Meaning |
|--------|---------|
| `rppl_bce` | BCE sub-loss per epoch |
| `rppl_proto` | Prototype contrastive sub-loss |
| `rppl_div` | Hinge diversity sub-loss (0 when hard negatives are already > `div_margin` apart) |
| `rppl_center` | Center loss sub-loss |
| `rppl_cons` | Consistency sub-loss |
| `rppl_geo_scale` | Warmup ramp (0 → 1 over `warmup_epochs`) |
| `rppl_proto_ema_norm` | L2 norm of the EMA wake prototype (should stabilise within ~20 batches) |

`train_rppl.py` is the dedicated experiment script.

**When to use:** Hard-negative mining regime with a large NWW pool; infinite training mode; any scenario where you want per-epoch visibility into embedding structure.

**When NOT to use:** Very small datasets where there are consistently < 2 wake samples per batch (EMA has no signal to stabilise from). Use Focal or SupCon instead. The 11 hyperparameters are not all tuned — start from defaults and consult the experiment spec in [`docs/research/rppl.md`](../research/rppl.md) before tweaking.

---

## MCU / Compute Regulariser

### SizeAwareLoss — `loss.py:1074`

**Intuition.** When searching architectures for a microcontroller target, you want accuracy per parameter as well as accuracy. SizeAware adds an L1 penalty on the weights, which pushes them towards zero and makes a model easier to prune and quantise. It also adds a parameter-count term that reports how far over budget an architecture is.

**Theory.** `L = BCE(logits, labels) + l1_weight · Σ|θ| + size_weight · max(0, n_params / param_budget − 1)`. Only the L1 term has a gradient. The parameter-count term is a constant for a given architecture: it raises the reported loss of an over-budget model, but cannot make one smaller. Choosing the architecture does that, for example in the genetic search of [`docs/guides/embedded.md`](../guides/embedded.md).

**Config:** `{"name": "size_aware", "weight": 1.0, "l1_weight": 1e-5, "size_weight": 0.1, "param_budget": 1024}`

**When to use:** MCU-target training where sparse weights help the deployed model; comparing the loss of architectures of different sizes.

**When NOT to use:** As a way to shrink a model during training — no term here removes parameters. A large `l1_weight` (above about 1e-3) outweighs the classification signal.

---

## Recommended Combinations

Starting points based on each loss's design intent above, not a benchmarked ranking — measure on your own data before trusting one combination over another.

| Scenario | Loss Config | Notes |
|----------|-------------|-------|
| Simple baseline | BCE alone | Start here |
| Imbalanced data | Focal (weight=1.0) | Replace BCE entirely |
| Better generalisation | LabelSmoothing (1.0) + SupCon (0.3) | Smooth labels + embedding quality |
| Few-shot | BCE (0.5) + ArcFace (0.5) + Center (0.2) | Maximise separation with few examples |
| Production | Focal (0.5) + SupCon (0.3) + Center (0.2) | Targets imbalance and embedding quality together; not benchmarked as a combination by this project |
| Noisy labels | LabelSmoothing (1.0) + MultiSimilarity (0.3) | Tolerates label noise |
| Maximum accuracy | BCE (0.5) + ArcFace (0.3) + SupCon (0.2) | Heavy but effective |
| Large NWW pool + infinite training | RPPL (1.0) | Best when mining loop provides hard negatives every epoch |
| MCU / genetic architecture search | SizeAware (1.0, `param_budget` 1024) | Sparse weights, and a higher loss for an over-budget model |
