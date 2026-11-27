# Latent / Feature-Space Augmentation and Perturbation for SSL (tabular + foundation-model embeddings), 2017–2026

Notes compiled 2026-11-27. Convention: items marked **[from memory, not re-fetched]** come from the researcher's prior knowledge, with a canonical URL attached. Their exact numbers were not checked in this session, so verify them before quoting in the thesis. Everything else was checked against a search result or a fetched page in this session.

---

## Q1. Feature-perturbation SSL methods (UniMatch, CCT, FeatMatch, ISDA, Manifold Mixup, latent mixup, MixMatch/ReMixMatch, VAT, AugMax): reported gains and domains

### Takeaway
Nearly all the evidence that feature-space perturbation helps SSL comes from **vision**, usually semantic segmentation or CIFAR/mini-ImageNet. There, feature perturbation is a *second, complementary* stream on top of strong input-space augmentation, and it updates a **trainable encoder**. None of these works shows gains from perturbing a **frozen** embedding in front of a small head. That frozen-embedding setup is the user's.

### Cited Findings
- **UniMatch (CVPR 2023)** uses "Unified Dual-Stream Perturbations". An image-level strong-augmentation stream runs alongside a feature-level perturbation stream (dropout on encoder features). It beat prior methods on Pascal, Cityscapes and COCO. The authors' later UniMatch V2 names "feature-level augmentation and dual-stream augmentation" as the two key practices — [arXiv 2208.09910](https://arxiv.org/abs/2208.09910); [CVPR page](https://cvpr.thecvf.com/virtual/2023/poster/22565); [UniMatch V2, arXiv 2410.10777](https://arxiv.org/html/2410.10777v2); [code](https://github.com/LiheYoung/UniMatch)
- In UniMatch the feature perturbation is applied to the *encoder output that feeds a trainable decoder*. Gradients from the consistency loss still reach the encoder, so the encoder representation changes — [arXiv 2208.09910](https://arxiv.org/abs/2208.09910) **[mechanism detail from memory, not re-fetched]**
- **CCT, Cross-Consistency Training (Ouali et al., CVPR 2020)**: a shared encoder feeds a main decoder plus auxiliary decoders. The auxiliary decoders see perturbed encoder features (feature noise, feature dropout, VAT on features, and others). Consistency is enforced on unlabeled data. Domain is semantic segmentation — [arXiv 2003.09005](https://arxiv.org/abs/2003.09005) **[from memory, not re-fetched]**
- **FeatMatch (ECCV 2020)** augments in feature space using within-class and across-class *prototypes* from clustering, stored in a memory bank. It is *added to* image augmentation inside a consistency loss. It was comparable to SOTA on CIFAR-10/SVHN, gave large gains on CIFAR-100 and mini-ImageNet (an absolute +17.44% on mini-ImageNet, per the v1 abstract), and was more robust to out-of-domain unlabeled data (DomainNet) — [arXiv 2007.08505](https://arxiv.org/abs/2007.08505); [ECCV](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/3009_ECCV_2020_paper.php); [code](https://github.com/GT-RIPL/FeatMatch)
- **ISDA (NeurIPS 2019)** estimates class-conditional covariance matrices of deep features online. It samples directions from N(0, λΣ_y) and *implicitly* minimises an upper bound of the expected CE over infinitely many augmentations, which becomes a robust CE loss with negligible extra cost. Gains were on ResNets/DenseNets for CIFAR-10/100 and ImageNet. The T-PAMI extension applies ISDA to SSL under consistency regularisation — [NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/15f99f2165aa8c86c9dface16fefd281-Abstract.html); [T-PAMI version, arXiv 2007.10538](https://arxiv.org/abs/2007.10538v4); [code](https://github.com/blackfeather-wang/ISDA-for-Deep-Networks)
- **Manifold Mixup (Verma et al., ICML 2019)** mixes hidden representations at a randomly chosen layer and *trains the layers below*, which flattens class representations. Its gains come from shaping the representation, not only the head — [arXiv 1806.05236](https://arxiv.org/abs/1806.05236) **[from memory, not re-fetched]**
- **MixMatch (NeurIPS 2019) / ReMixMatch (ICLR 2020)** use input-space mixup plus sharpening, and ReMixMatch adds distribution alignment and augmentation anchoring. Neither is a latent method in its original form. The vision gains depend mainly on strong *input* augmentation — [MixMatch arXiv 1905.02249](https://arxiv.org/abs/1905.02249); [ReMixMatch arXiv 1911.09785](https://arxiv.org/abs/1911.09785) **[from memory, not re-fetched]**
- **VAT (Miyato et al., TPAMI 2018)** adds an adversarial perturbation in the direction that most changes the model's output distribution (KL), found by power iteration, and enforces smoothness there. It has been applied to inputs and to embeddings (text word embeddings) — [arXiv 1704.03976](https://arxiv.org/abs/1704.03976) **[from memory, not re-fetched]**
- **AugMax (NeurIPS 2021)** adversarially composes *input* augmentations for robustness. It is not an SSL or latent method, so it is weakly relevant here — [arXiv 2110.13771](https://arxiv.org/abs/2110.13771) **[from memory, not re-fetched]**
- **DeVries & Taylor (ICLR 2017 workshop)** worked in a learned (autoencoder/seq) feature space. **Extrapolation** between near neighbours helped (Arabic Digits error 1.36% → 0.74%, AUSLAN 1.53% → 1.21%). **Interpolation** gave small or negative gains for supervised models. These numbers come from a third-party review, not the paper's tables — [arXiv 1702.05538](https://arxiv.org/pdf/1702.05538); [review](https://liner.com/review/dataset-augmentation-in-feature-space) (secondary)

### Inferences
- The common pattern of success is **(trainable encoder) + (strong input aug) + (feature perturbation as an extra regulariser)**. The user's setup has a frozen TabPFN embedding, no meaningful input augmentation for tables, and perturbation applied only to a small head. That removes the main mechanism (representation shaping), so ≈0 gain is the expected result, not a surprise.
- The DeVries & Taylor finding (interpolation ≈ useless, extrapolation helps a bit) matches the user's latent mixup ≈ 0 result.
- VAT-style adversarial perturbation is the closest analogue to the supervisor's "adversarial rotation toward the decision boundary". In vision its benefit is smoothing the *encoder* function. On a frozen embedding it can only smooth the head, and the TabPFN-derived embedding is already nearly linearly separable (see Q2).

### Gaps
- Exact ablation numbers for UniMatch's feature-perturbation stream alone, and for CCT, were not retrieved this session.
- No source found applies UniMatch/CCT-style feature perturbation to *tabular* SSL with a reported gain.

---

## Q2. Latent augmentation for tabular data specifically (TabMDA, VAE/diffusion latents, SCARF, class-conditional sampling, TabPFN/TabICL embeddings 2024–2026)

### Takeaway
The only well-documented TFM-embedding augmentation, **TabMDA**, gives big gains to *weak* classifiers (KNN, RF, DT, XGB: +7 to +10 balanced-accuracy points). It gives ≈0 to **logistic regression**, the most head-like learner, and it was never compared against augmenting TabPFN itself. That fits the user's ≈0 result. A second, likely more important finding: **TabPFN train embeddings and test/unlabeled embeddings come from different distributions** unless extracted with a leave-fold-out scheme. This is a concrete, checkable failure cause.

### Cited Findings
- **TabMDA (ICML 2024)** embeds samples with the TabPFN encoder. "In-context subsetting" re-encodes each training point under K stratified random context subsets and keeps its label, which produces label-invariant variants (K×N embeddings). The method is training-free and was tested on 6 datasets with 20–500 training samples — [arXiv 2406.01805](https://arxiv.org/html/2406.01805v2); [ICML](https://icml.cc/virtual/2024/38372); [code](https://github.com/AdrianBZG/TabMDA)
- TabMDA results (avg balanced accuracy): KNN 67.43 → 77.50, RF 67.00 → 77.14, XGB 69.59 → 77.16, DT 53.06 → 60.83, **LogReg 78.70 → 79.38 (+0.68, and worse in some settings, e.g. biodeg-100: 79.06 → 77.37)**. TabPFN alone scored 73.77 and was *not* augmented. **No MLP was evaluated.** In-context subsetting contributes about 3 points over the full context. On the synthetic fourier dataset, which lies outside TabPFN's prior, RF *dropped* (73.20 → 60.48) — [arXiv 2406.01805](https://arxiv.org/html/2406.01805v2)
- **"A Closer Look at TabPFN v2" (2025)**: train rows' output tokens carry true labels while test rows carry dummy labels. This produces "surprisingly discrepant feature distributions", and a linear classifier on the vanilla embeddings performs poorly on test. Their fix is **leave-one-fold-out extraction** (e.g. 10 folds: each fold is embedded with dummy labels, with the other folds as context). With that fix, linear probes on intermediate or combined layers match or beat TabPFN v2 (avg rank: TabPFN v2 2.69, vanilla 5.97, layer-12 2.12, combined 1.94, across 29 datasets). Embeddings are "nearly linearly separable". Unsupervised extraction variants (Dummy 4.90, Permute 3.69) are worse — [arXiv 2502.17361](https://arxiv.org/html/2502.17361v2)
- **TabPFGen** turns TabPFN into an energy-based class-conditional generator for *input-space* augmentation — mentioned in [arXiv 2505.20003 search snippet](https://arxiv.org/html/2505.20003v2) **[not fetched; details unverified]**
- **TabICLv2 (Feb 2026)** has open weights. It builds fixed-dimensional *row embeddings* through column-then-row attention *before* ICL, so its row embeddings are less label-context-entangled than TabPFN's output tokens — [arXiv 2602.11139](https://arxiv.org/html/2602.11139)
- **2026 TFM-distillation preprints** (search snippets only): (a) one distils TabICLv2, TabPFN v2.6 and LimiX into GBDT students and reports that **stratified out-of-fold teacher labelling** is the key fix, because without it ICL distillation gives students *worse than hard-label training* — [arXiv 2605.18702 or 2605.18654](https://arxiv.org/html/2605.18702v1) **[snippet only; which ID matches which paper is unverified]**; (b) a healthcare benchmark (19 datasets, 6 teachers) reports tree students give the best accuracy/calibration/fairness trade-off, while **MLP distillation and naive multi-teacher averaging are less consistently beneficial**. Soft labels can leak memorised training points — [arXiv 2605.18654](https://arxiv.org/html/2605.18654v1) **[snippet only, unverified]**
- **SCARF (ICLR 2022)** corrupts a random subset of features by resampling from the empirical marginals in *input* space for contrastive pretraining. It is not an embedding-space method — [arXiv 2106.15147](https://arxiv.org/abs/2106.15147) **[from memory, not re-fetched]**
- **VIME (NeurIPS 2020)** uses mask + feature-value-estimation pretext and consistency with input masking for tabular SSL — [NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/7d97667a3e056acab9aaf653807b4a03-Abstract.html) **[from memory, not re-fetched]**
- "Rethinking Data Augmentation for Tabular Data in Deep Learning" (2023) proposes a tabular augmentation for contrastive/SSL. The PDF could not be parsed this session, so its findings are **unverified** — [arXiv 2305.10308](https://arxiv.org/pdf/2305.10308)
- A survey of tabular augmentation, including generative/latent methods — [arXiv 2407.21523](https://arxiv.org/pdf/2407.21523) **[not fetched]**
- Causal data augmentation for fine-tuning TFMs (2026) — [arXiv 2601.04110](https://arxiv.org/pdf/2601.04110) **[not fetched; title only]**
- No 2024–2026 paper was found that does **semi-supervised learning with latent augmentation on TabPFN/TabICL embeddings** and reports a gain over the TFM itself. One search agent explicitly found none combining all three — [search context: arXiv 2505.20003](https://arxiv.org/html/2505.20003v1)

### Inferences
- **Check first:** how did the user extract TabPFN-3.5 embeddings for labeled, unlabeled and test rows? If labeled rows were embedded as context (true-label tokens) and unlabeled/test rows as queries, the head is trained on one distribution and evaluated on another. Latent augmentation on the train-side distribution then cannot transfer. The fix is OOF / leave-fold-out extraction for *all* rows the head trains on ([arXiv 2502.17361](https://arxiv.org/html/2502.17361v2)).
- TabMDA's gains come mostly from giving *weak, non-smooth learners* (trees, KNN) a smooth, TFM-shaped representation. Its strong learner (LogReg) gained ≈0. An MLP head on TabPFN embeddings resembles LogReg, so ≈0 is consistent with the paper's own data.
- TabMDA itself does not claim to beat TabPFN as a predictor. The paper's comparison is "classifier + TabMDA" vs "TabPFN alone" at 73.77, and TabMDA-KNN/RF/XGB at about 77 do exceed that. That is the closest published evidence that a student on TFM embeddings *can* exceed the TFM teacher. It is classification only, n ≤ 500, and TabPFN v1.

### Gaps
- No published results for TabMDA-style augmentation on **regression** or **ordinal** targets.
- No published results for TabPFN v2.5/3.x embeddings with latent augmentation. Version naming in 2026 preprints (v2.5 vs v2.6) is inconsistent and unverified.
- VAE/diffusion-*latent* augmentation for tabular SSL (e.g. TabSyn-latent sampling for SSL) was not researched in this session's budget.

---

## Q3. Semantic / learned directions: ISDA, DeVries & Taylor, Distribution Calibration (Free Lunch)

### Takeaway
Class-statistics-based feature sampling is the latent family best matched to "few labels + frozen embedding". **Distribution Calibration** was designed exactly for that: a frozen backbone and a simple classifier, with base-class statistics borrowed for the few-shot classes. Its premise is that a *data-rich source of statistics* exists. With 1% labels the per-class covariance is badly estimated, unless the statistics come from pseudo-labeled unlabeled data or from TabPFN's own predictive structure.

### Cited Findings
- **Free Lunch for Few-shot Learning: Distribution Calibration (Yang, Liu, Xu; ICLR 2021 oral)** calibrates each few-shot class's Gaussian (mean and covariance) by transferring statistics from the most similar data-rich base classes. It then samples many features from the calibrated distribution and trains LogReg/SVM on real plus sampled features. It works on off-the-shelf pretrained feature extractors with no extra parameters. It also assumes per-dimension Gaussianity, and applies a Tukey power transform to make features more Gaussian. Reported results: about +5% on miniImageNet over the next best, and tieredImageNet LR 78.19% (5w1s) / 89.90% (5w5s) — [arXiv 2101.06395](https://arxiv.org/abs/2101.06395); [ICLR](https://iclr.cc/virtual/2021/poster/2633) (the Tukey transform detail is **[from memory]**)
- **ISDA**: covariance estimated online per class, then augmentation along N(0, λΣ_y) implemented implicitly as a robust CE loss. There is an SSL extension under consistency regularisation — [NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/15f99f2165aa8c86c9dface16fefd281-Abstract.html); [arXiv 2007.10538](https://arxiv.org/abs/2007.10538v4)
- **DeVries & Taylor**: extrapolation in feature space > interpolation — [arXiv 1702.05538](https://arxiv.org/pdf/1702.05538) (numbers via a [secondary review](https://liner.com/review/dataset-augmentation-in-feature-space))
- **FeatMatch**: class-prototype-based feature augmentation for SSL, with gains largest on harder or many-class datasets — [arXiv 2007.08505](https://arxiv.org/abs/2007.08505)

### Inferences
- The user's tested latent augmentations (Gaussian, zero-out, dropout, angular rotation) are **class-agnostic, isotropic or near-isotropic**. ISDA and Distribution Calibration both argue that useful feature-space variation is **anisotropic and class-conditional**, following the directions along which the class actually varies. Isotropic noise mostly moves points off the data manifold. With an already linearly separable embedding it adds little beyond L2-like smoothing. This is a plausible reason for the ≈0 result. Angular rotation hurting regression MSE fits too: the norm and direction of a regression embedding encode the target, so rotating them corrupts the label.
- Still worth trying on Pen Digits (10 classes, macro-F1): **Distribution Calibration on OOF TabPFN embeddings**, with class statistics from (labeled + high-confidence pseudo-labeled) unlabeled rows, then a LogReg head. It is cheap and closed-form. The honest expected outcome is still ≈ teacher (see Q5).
- For regression and ordinal targets, the class-conditional analogue is **target-bin-conditional covariance**: bin y into quantiles or ordinal levels and sample within a bin. To my knowledge this has no direct published benchmark for tabular SSL (see Gaps).

### Gaps
- No published application of Distribution Calibration or ISDA to tabular data or TFM embeddings was found.
- No source found for a regression- or ordinal-conditional ISDA variant.

---

## Q4. Regression- and ordinal-specific latent augmentation (C-Mixup, RankUp, SSR-RCUS, anchor/label-aware mixing)

### Takeaway
For regression, the established lesson is that **mixing partners must be label-close**, as in C-Mixup's label-similarity sampling. Uniform mixup in input or latent space produces wrong targets. RankUp and SSR-RCUS address SSR mainly through *ranking/ordinal consistency* rather than augmentation strength.

### Cited Findings
- **C-Mixup (NeurIPS 2022)** samples mixup partners with probability based on *label* similarity (a Gaussian kernel on |y_i − y_j|) instead of uniformly. Vanilla mixup on regression can produce badly wrong labels. Using label distance beats using feature distance. It reported +6.56% in-distribution, +4.76% task generalisation and +5.82% OOD robustness relative to the best prior method, over 11 datasets including tabular — [arXiv 2210.05775](https://arxiv.org/abs/2210.05775); [NeurIPS](https://neurips.cc/virtual/2022/poster/55153); [code](https://github.com/huaxiuyao/C-Mixup)
- **RankUp (NeurIPS 2024)** adds an auxiliary pairwise ranking classifier trained alongside regression, so classification SSL methods (FixMatch-style) can be applied to the ranker. It also adds Regression Distribution Alignment (RDA) to refine pseudo-labels. It reported SOTA on vision, audio and NLP regression — [arXiv 2410.22124](https://arxiv.org/abs/2410.22124v1); [NeurIPS](https://neurips.cc/virtual/2024/poster/94365); [code](https://github.com/pm25/semi-supervised-regression)
- **SSR-RCUS (AAAI 2026)**, "Semi-Supervised Regression by Preserving Ranking Relationships Between Close Unlabeled Samples", builds on RankUp — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/39487)

### Inferences
- If the user's latent mixup for SSR-RCUS or RankUp mixed *arbitrary* pairs, it violated the C-Mixup lesson. A latent C-Mixup variant (partners sampled by teacher-predicted-y similarity for unlabeled rows) is the principled version and is cheap to try. Expect a small effect: C-Mixup's gains are modest single-digit percentages even with a trainable encoder.
- For NHANES ordinal (QWK), any augmentation that widens prediction spread can inflate raw QWK without better ranking. The user already observed this artifact. Evaluating at fixed thresholds or with distribution-matched (rank-quantile) thresholds, plus a non-spread-sensitive metric such as ordinal MAE or Spearman, is needed to separate a real gain from the artifact.

### Gaps
- No published latent-space (as opposed to input-space) C-Mixup result for tabular SSL was found.
- No ordinal-regression-specific latent augmentation paper was found in this session.

---

## Q5. Diagnosis: why latent augmentation on a frozen teacher's embedding cannot beat the teacher, and when it can

### Takeaway
A head trained on a frozen teacher embedding, with augmentations that create no new information, is in the information-theoretic sense a *reparameterisation of the teacher*. Its ceiling is roughly the teacher plus variance reduction. Beating the teacher needs **new information** (a different view of the raw features, true labels the teacher didn't condition on, or ensembling over diverse views) or a **better inductive bias** for a specific failure mode of the teacher. The published distillation literature shows students *can* exceed teachers, and that fidelity and accuracy decouple.

### Cited Findings
- **Does Knowledge Distillation Really Work? (Stanton et al., NeurIPS 2021)**: students often fail to match teachers even with enough capacity, mainly because of optimisation difficulty. Higher fidelity does not always mean better accuracy: in a CIFAR-100 experiment, adding GAN samples raised fidelity but lowered test accuracy. The best augmentation for fidelity (MixUp) reached only about 85% teacher-student agreement — [arXiv 2106.05945](https://arxiv.org/abs/2106.05945v2); [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/376c6b9ff3bedbbea56751a84fffc10c-Abstract.html); [poster](https://izmailovpavel.github.io/files/gnosis/poster.pdf)
- A follow-up (2024) reaffirms that higher teacher-student fidelity does not consistently improve student accuracy — [arXiv 2405.00739](https://arxiv.org/pdf/2405.00739v1.pdf) **[snippet only]**
- **Students exceeding teachers**: Born-Again Networks, where a same-size student beats its teacher on CIFAR/PTB — [arXiv 1805.04770](https://arxiv.org/abs/1805.04770) **[from memory, not re-fetched]**. Noisy Student, where an *equal or larger* student, with **input noise** (RandAugment, dropout, stochastic depth) on unlabeled data, beats its teacher on ImageNet. Its stated key ingredients are a student at least as large as the teacher and noise on the *student*, applied to raw inputs — [arXiv 1911.04252](https://arxiv.org/abs/1911.04252) **[from memory, not re-fetched]**
- **TFM → GBDT distillation 2026**: OOF teacher labelling is required. Without it, students are worse than hard-label training — [arXiv 2605.18702](https://arxiv.org/html/2605.18702v1) **[snippet only, unverified]**. A healthcare benchmark finds MLP students and naive multi-teacher averaging less consistently beneficial than tree students — [arXiv 2605.18654](https://arxiv.org/html/2605.18654v1) **[snippet only, unverified]**
- **TabMDA**: classical learners trained on augmented TabPFN embeddings exceed TabPFN-alone accuracy (about 77 vs 73.77 balanced accuracy, n ≤ 500, TabPFN v1) — [arXiv 2406.01805](https://arxiv.org/html/2406.01805v2)
- Linear probes on fold-out TabPFN v2 intermediate or combined-layer embeddings *match or beat* TabPFN v2's own predictions (avg rank 1.94 vs 2.69) — [arXiv 2502.17361](https://arxiv.org/html/2502.17361v2)

### Inferences (reasoning, not directly sourced)
- **Data-processing argument:** if the head sees only z = f_teacher(x), and augmentation T(z) is label-agnostic noise, then I(Y; T(z)) ≤ I(Y; z). Augmentation can only reduce estimator variance, i.e. regularise the head. When the head is already low-variance (a small MLP or linear head on a nearly linearly separable embedding) and the teacher's own predictive head is near-Bayes-optimal on z, there is no headroom. ≈0 is therefore the *predicted* outcome, which matches the user's results.
- **Teacher pseudo-labels on unlabeled rows add no information either.** They are a deterministic function of (context, x), which the teacher already used. SSL helps a student only when the student's hypothesis class or input view differs from the teacher's, or when the teacher is noisy in a way consistency can average out.
- **Conditions under which a student can beat the TabPFN teacher (worth trying):**
  1. **Fix the embedding mismatch first:** OOF/leave-fold-out extraction ([2502.17361](https://arxiv.org/html/2502.17361v2)). This alone gave the linear probe a better avg rank than TabPFN v2.
  2. **Multi-layer embeddings:** combining intermediate layers beat the final layer ([2502.17361](https://arxiv.org/html/2502.17361v2)). The intermediate layers carry information the teacher's head doesn't use linearly.
  3. **Concatenate raw features with the embedding** (student sees x and z), so the student can fix systematic TFM errors, e.g. the fourier-type prior mismatch in [TabMDA](https://arxiv.org/html/2406.01805v2). This is my inference, not a published tabular-SSL result.
  4. **Ensemble across contexts:** TabMDA's in-context subsetting is effectively a bagging-over-contexts ensemble. Averaging TabPFN predictions over K context subsets, or over TabPFN plus TabICLv2 plus a GBDT, is an honest source of gain. TabPFN already ensembles internally, so the margin may be small.
  5. **Stronger or different student:** Noisy Student needs student ≥ teacher. For tabular data the 2026 snippets favour **GBDT students** over MLPs.
  6. **Context-is-the-bottleneck regime:** at 30% labels on Superconductivity (about 21k rows total, so about 6k labeled), TabPFN's context limits or subsampling may bind. A student trained on all rows with OOF teacher labels could then add information. At 1% labels this effect is absent.
- **Latent methods still worth a cheap run (ranked by prior plausibility):** (i) OOF + multi-layer TabPFN embeddings into a LogReg/ridge/GBDT head, with no augmentation, as the right baseline; (ii) TabMDA in-context subsetting feeding a **GBDT/KNN** head rather than an MLP, which is where TabMDA's gains were; (iii) Distribution-Calibration / ISDA-style class- or bin-conditional covariance sampling for Pen Digits; (iv) latent C-Mixup with label-close partners for Superconductivity. Drop isotropic Gaussian, zero-out, angular and adversarial rotation on frozen embeddings; theory and the user's own evidence agree they cannot add information.

### Gaps
- No formal published theorem was found for "a student on a frozen teacher embedding with label-agnostic latent augmentation cannot beat the teacher". The data-processing argument above is my reasoning, so present it as such.
- Noisy Student and Born-Again details were not re-fetched this session.
- The 2026 TFM-distillation preprints were seen only as search snippets. Fetch them before citing numbers.
