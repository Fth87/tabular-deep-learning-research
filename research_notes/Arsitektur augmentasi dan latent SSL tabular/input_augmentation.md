# Input-level (feature-space) augmentation and synthetic data for few-label tabular learning (2020–2026)

Legend: **[fetched]** = claim checked against the page this session (2026-11-27). **[unverified: prior knowledge]** = from the researcher's background knowledge; the URL is the canonical paper link but the page was NOT opened this session, so check the specific numbers before citing them in the thesis.

Context for the writer: the user's thesis setup is few-label tabular SSL (NHANES ordinal/QWK, Pen Digits macro-F1, Superconductivity MSE; 1/10/30% labels). Prior result: TabCutMix, TabCutMix+, SCARF, quantile resampling, Gaussian noise, zero-out masking and k-NN Block-Gibbs on TabM all land within seed noise of each other. The base learner is now a frozen TabPFN-3.5.

---

## Q1. Corruption/masking families (VIME, SCARF, SubTab, TabCutMix, Mixup/C-Mixup), reported gains, failure modes, label-preserving vs label-changing

### Takeaway
Corruption families (mask/replace with marginal samples, feature swap between rows, Gaussian noise) are the standard "views" for tabular SSL. Their reported gains come mostly from MLP/transformer backbones trained from scratch, and none is shown to be label-preserving in general. For regression, plain mixup can produce wrong labels, and the documented fixes are label-aware pair sampling (C-Mixup) or anchor-regression-based augmentation (ADA). TabCutMix was originally proposed to reduce memorization in diffusion generators, not as an SSL view.

### Cited Findings
- **SCARF** (Bahri, Jiang, Tay, Metzler; ICLR 2022 spotlight) builds contrastive views by corrupting a random subset of features, replacing them with draws from each feature's empirical marginal. Across 69 OpenML-CC18 classification datasets it improves accuracy in the fully supervised, noisy-label and limited-label (semi-supervised) settings, and it works alongside other strategies. The abstract gives no numbers and covers classification only. [fetched] — [arXiv 2106.15147](https://arxiv.org/abs/2106.15147)
- **VIME** (Yoon et al., NeurIPS 2020) uses mask generation plus a pretext estimator for mask vectors and feature reconstruction. Masked values are replaced with samples from the empirical marginal (the same corruption as SCARF), and the semi-supervised part adds a consistency loss over multiple corrupted copies of unlabeled rows. [unverified: prior knowledge] — [NeurIPS 2020 proceedings](https://proceedings.neurips.cc/paper/2020/hash/7d97667a3e056acab9aaf653807b4a03-Abstract.html)
- **SubTab** (Ucar, Hajiramezanali, Edwards; NeurIPS 2021) splits the feature set into (overlapping) column subsets as views and reconstructs the full row from a subset. It is a "column-subsampling" augmentation, the same family as TabPFN's feature subsampling. [unverified: prior knowledge] — [arXiv 2110.04361](https://arxiv.org/abs/2110.04361)
- **Mask Token Replacement (MTR)** (Onishi & Meguro, 2023 preprint) is an embedding-level augmentation for Transformer tabular models that replaces the mask token with part of each tokenized column. Across 13 datasets it is reported as "competitive with existing augmentation methods" in supervised and self-supervised (contrastive) settings. The abstract gives no numbers. [fetched] — [arXiv 2305.10308](https://arxiv.org/abs/2305.10308)
- **TabCutMix / TabCutMixPlus** (Fang, Jiang et al.; ICML 2025): TabCutMix swaps randomly selected feature segments between random **same-class** training pairs, which makes it label-preserving by construction only for classification. TabCutMixPlus groups correlated features and swaps them together to keep the structure intact. The stated purpose is to *mitigate memorization in tabular diffusion models*, not to serve as an SSL view. The paper also finds that memorization grows with training epochs. [fetched via search snippet] — [arXiv 2412.11044](https://arxiv.org/abs/2412.11044), [ICML 2025 poster](https://icml.cc/virtual/2025/poster/45667)
- Follow-up **DynamicCut / DynamicCutMix** removes samples with high early "memorization intensity" and can be combined with TabCutMix. [fetched via search snippet] — [arXiv 2505.22322](https://arxiv.org/html/2505.22322v2)
- **C-Mixup** (Yao et al., NeurIPS 2022): mixup applied directly to regression labels "can result in arbitrarily incorrect labels". C-Mixup samples mixing partners with probability that depends on label similarity. Its theory shows label similarity gives lower MSE than vanilla mixup or feature-similarity pairing. Across 11 datasets (tabular to video) it reports gains of 6.56% in-distribution, 4.76% task generalization and 5.82% OOD over the best prior method. [fetched via search snippet] — [arXiv 2210.05775](https://arxiv.org/abs/2210.05775), [NeurIPS poster](https://neurips.cc/virtual/2022/poster/55153)
- **RC-Mixup** combines C-Mixup with multi-round robust training for noisy regression labels and beats C-Mixup on noisy benchmarks. This is relevant because pseudo-labels in SSL are noisy labels. [fetched via search snippet] — [arXiv 2405.17938](https://arxiv.org/html/2405.17938v2)
- **Anchor Data Augmentation (ADA)** (Schneider, Goshtasbpour, Perez-Cruz; NeurIPS 2023) turns anchor regression (a distributionally robust method) into an augmentation for nonlinear over-parametrized regression. It is reported as competitive with C-Mixup. The motivating observation is that interpolation-based augmentation can hurt regression when it mixes distant samples. Code: github.com/noraschneider/anchordataaugmentation. [fetched via search snippet] — [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ecc9b6dfdbe374c0a3364ff81cd28642-Abstract.html), [arXiv 2311.06965](https://arxiv.org/pdf/2311.06965)
- **Regularization cocktails** (Kadra et al., NeurIPS 2021) treat mixup, cutmix and other input augmentations as part of a per-dataset searched set of regularizers for MLPs. The best augmentation is dataset-dependent, which matches the user's "no single winner" result. [unverified: prior knowledge] — [arXiv 2106.11189](https://arxiv.org/abs/2106.11189)
- **Rubachev et al.** (2022) find that, for tabular DL, target-aware pretraining objectives (e.g., using labels or target-aware corruption) beat generic SSL corruption objectives. Generic masking pretraining gives small or inconsistent gains. [unverified: prior knowledge] — [arXiv 2207.03208](https://arxiv.org/abs/2207.03208)
- **DACL** (Verma et al., ICML 2021) uses Mixup-noise as a domain-agnostic contrastive augmentation and reports benefits on tabular data where no domain augmentations exist. [unverified: prior knowledge] — [arXiv 2011.04419](https://arxiv.org/abs/2011.04419)
- **HYTREL** (NeurIPS 2023) is a hypergraph-based *table representation* model for table-understanding tasks (relational/web tables with text cells). It is not an input augmentation method and is probably not relevant to numeric few-label SSL. [unverified: prior knowledge] — [arXiv 2307.08623](https://arxiv.org/abs/2307.08623)

### Inferences
- **Label-preserving status by family:** (a) same-class swaps (TabCutMix) preserve labels only for classification and rely on class-conditional feature independence, which breaks for ordinal or continuous targets. (b) Marginal-replacement corruption (SCARF/VIME) is off-manifold and label-*agnostic*: it preserves the label only when the corrupted features are irrelevant. (c) Mixup changes the label by design, and for regression and ordinal targets it should be label-aware (C-Mixup, or mixing only within a narrow target band). (d) Small Gaussian noise is approximately label-preserving when the target is locally smooth. That fits the user's Tikhonov finding (see Q4).
- For the NHANES ordinal target, the closest documented analogues are C-Mixup with label-distance kernels and ADA. Neither paper was evaluated on ordinal/QWK targets.
- None of these papers evaluates the augmentation as an input view for a *frozen in-context* learner. All gains reported above are for trained networks.

### Gaps
- No paper found that benchmarks SCARF vs TabCutMix vs Gaussian noise as FixMatch/RankUp weak/strong views on the same backbone with multiple seeds. The user's own negative result appears to be novel evidence.
- No numerical results for VIME/SubTab/SCARF were checked this session (abstracts only).
- No ordinal-specific tabular augmentation paper was found.

---

## Q2. Generative augmentation (TabDDPM, TabSyn, CTGAN/TVAE, TabPFN-based, LLM-based) and evidence that synthetic data helps few-label accuracy

### Takeaway
The evidence is mixed and leans negative for generic generators. Manousakas & Aydöre (2023) found no consistent gain from SOTA generators over training on the real rows alone, and TabEBM (NeurIPS 2024) reports that most modern generators *underperform the no-augmentation baseline* at small n. The methods that do help consistently in the low-data regime are those built on a pretrained tabular in-context model (TabEBM and TabPFGen, both on TabPFN) or on an LLM prior with curation (CLLM). Their gains shrink as n grows and are classification-only, except for a 2026 policy-guided diffusion method (TAP) that also reports regression gains.

### Cited Findings
- **Manousakas & Aydöre (ICML 2023 DMLR workshop):** they benchmarked synthetic tabular data for augmentation, class balancing and summarization. "Popular state-of-the-art methods are not yet able to consistently outperform using only the original training datapoints". Balancing gave marginal gains on some datasets, and the authors conclude there is "not enough evidence to claim that synthetic tabular data is useful for ML training." [fetched via search snippet] — [arXiv 2306.15636](https://arxiv.org/html/2306.15636v1)
- **TabEBM** (Margeloiu, Jiang, Simidjievski, Jamnik; NeurIPS 2024) builds a distinct energy-based model per class from **TabPFN** logits on a surrogate binary task. It is training-free, samples with SGLD, and is described as general to any gradient-based classifier that outputs logits.
  - Setup: 8 OpenML datasets, N_real ∈ {20, 50, 100, 200, 500}, 500 synthetic samples, 6 downstream predictors, 10 splits.
  - Average rank (lower is better per the text; the paper's caption is inconsistent): TabEBM 1.21, SMOTE 3.03, TabPFGen 3.15, **no-augmentation baseline 3.30**, TabDDPM 6.39, CTGAN 7.48.
  - Examples of balanced accuracy: steel N=50, baseline 75.06 → TabEBM 80.50, CTGAN 63.70, TabDDPM 65.85. texture N=50, 72.40 → 78.90. biodeg N=500, baseline 82.63 > TabEBM 82.29.
  - Quotes: "most modern benchmark generators underperform even the Baseline" at low n, and "the performance gains decrease as the sample size increases." Benchmark generators also degrade with more classes and more imbalance. Classification only, no regression.
  - [fetched] — [arXiv 2409.16118](https://arxiv.org/html/2409.16118v3), [NeurIPS 2024 poster](https://neurips.cc/virtual/2024/poster/95948)
- **TabPFGen** (Ma, Dankar, Stein, Yu, Caterini; Layer 6, 2024 preprint) turns TabPFN into an energy-based generative model with no extra training. It reports "strong results" on augmentation, class balancing and imputation, with no numbers in the abstract. In TabEBM's benchmark it ranks third (3.15), just ahead of the no-augmentation baseline (3.30). [fetched] — [arXiv 2406.05216](https://arxiv.org/abs/2406.05216)
- **TabPFN unsupervised `generate_synthetic_data`** (tabpfn-extensions) is imputation-based. It starts from an all-NaN matrix and fills features one by one, each conditioned on the features already generated. Parameters: `n_samples=100, t=1.0, n_permutations=3`. The extensions are flagged as experimental and less tested than core TabPFN. [fetched via search snippet] — [Prior Labs docs](https://priorlabs.ai/reference/tabpfn_extensions/unsupervised/unsupervised), [example script](https://github.com/PriorLabs/tabpfn-extensions/blob/main/examples/unsupervised/generate_data.py)
- **Tugnoli et al. (UAI 2026):** TabPFN synthetic-data quality "depends heavily on the order of the features". Orderings that conflict with the causal structure produce spurious correlations, especially at colliders. Sampling each variable conditioned on its causal parents (a DAG, or a partial DAG orienting the collider edges) improves quality without retraining. [fetched] — [arXiv 2603.10254](https://arxiv.org/abs/2603.10254)
- **CLLM** (Seedat, Huynh, van Breugel, van der Schaar). Venue note: **ICML 2024 (PMLR 235)**, not NeurIPS 2024 as the brief says.
  - Method: prompts a frozen LLM in-context with a small real set (below ~100 samples), then curates the generated rows with learning-dynamics signals (confidence and aleatoric uncertainty) from a model trained on the real data.
  - Results: beats six tabular generators and augmenters on downstream performance across 7 datasets. The curation step improves *every* generator, LLMs included.
  - [fetched via search snippet] — [arXiv 2312.12112](https://arxiv.org/abs/2312.12112v3), [PMLR](https://proceedings.mlr.press/v235/seedat24a.html)
- **TAP — Active Tabular Augmentation via Policy-Guided Diffusion Inpainting** (Zhang, Yang, Prenkaj, Kasneci; ICML 2026). It names a "fidelity–utility gap": realistic samples are not necessarily useful ones. A learner-conditioned policy steers diffusion inpainting toward high-utility regions, with gating that controls when synthetic rows are injected. Under severe scarcity on 7 datasets it reports up to +15.6 pp accuracy and up to −32% regression RMSE. The baselines are not named in the abstract. [fetched] — [arXiv 2605.10315](https://arxiv.org/abs/2605.10315)
- **DiffICL** (2026): reported as the only deep generator in its evaluation whose augmentation improved accuracy. All others "universally degrade" performance vs the real-data baseline. [fetched via search snippet only, unverified details] — [arXiv 2605.04911](https://arxiv.org/pdf/2605.04911)
- **GenPFN** (late-2026 arXiv): an in-context foundation-model approach for augmenting small engineering (regression) datasets, compared against CTGAN, TVAE and TabDDPM. The snippet reports a 62.1% reduction in estimated AutoGluon validation MSE relative to context-only training, derived from regression fits. [fetched via search snippet only, unverified] — [arXiv 2611.14804](https://arxiv.org/pdf/2611.14804v1)
- **TabStruct** (ICLR 2025 DeLTa workshop) benchmarks 9 generators on 7 datasets and concludes that existing generators "struggle to capture the underlying structure of tabular data". [fetched via search snippet] — [arXiv 2503.09453](https://arxiv.org/pdf/2503.09453)
- **Health data (BMC Med Inform Decis Mak 2025):** 13 datasets, 4 generators, boosted trees. Augmentation helped most with high-cardinality categoricals and low baseline AUC, and no single generator consistently won. [fetched via search snippet] — [Springer](https://link.springer.com/article/10.1186/s12911-025-03266-3)
- Base generators:
  - CTGAN/TVAE (Xu et al., NeurIPS 2019) [unverified: prior knowledge] — [arXiv 1907.00503](https://arxiv.org/abs/1907.00503)
  - TabDDPM (Kotelnikov et al., ICML 2023) [unverified] — [arXiv 2209.15421](https://arxiv.org/abs/2209.15421)
  - TabSyn (Zhang et al., ICLR 2024, latent diffusion) [unverified] — [arXiv 2310.09656](https://arxiv.org/abs/2310.09656)
  - GReaT (Borisov et al., ICLR 2023, fine-tuned LLM on text-serialized rows) [unverified] — [arXiv 2210.06280](https://arxiv.org/abs/2210.06280)
  - These are typically evaluated on fidelity and train-on-synthetic utility (TSTR) at moderate or large n, not on few-label augmentation.

### Inferences
- For a frozen TabPFN downstream learner, synthetic rows act as *extra context*. TabEBM and TabPFGen already draw on TabPFN's own prior, so adding their samples back into TabPFN's context may add little information (a circularity risk). Their published gains are for *other* downstream classifiers. This has not been tested in the found sources.
- None of the strong low-data methods (TabEBM, TabPFGen, CLLM) supports regression or ordinal targets out of the box. TAP and GenPFN claim regression gains but are very recent and unreplicated.
- Curation (CLLM) or utility-gating (TAP) appears to be the ingredient that separates helpful from harmful synthetic data. This mirrors pseudo-label confidence filtering in SSL.

### Gaps
- No source found that tests synthetic augmentation *as context for TabPFN itself* in the few-label setting.
- No source found that reports synthetic augmentation gains for ordinal targets / QWK.
- TAP, DiffICL and GenPFN numbers come from abstracts or snippets only.

---

## Q3. Augmentation for in-context learners (TabPFN ensembles, feature/row subsampling, TTA, context augmentation/TabMDA, permutations)

### Takeaway
TabPFN's built-in "test-time augmentation" (an ensemble over feature permutations, preprocessing transforms and class shuffles) helps only marginally for v2. An independent analysis measured median relative gains of about 0.2–0.34% for 2–16 members, and TabPFN v2's random feature tokens make it largely order-invariant, so permutation ensembling matters less than in v1. Context-level augmentation (TabMDA in-context subsetting) is reported to give larger gains, but for *other* classifiers trained on TabPFN embeddings, not for TabPFN's own predictions.

### Cited Findings
- **Ye, Liu, Chao, "A Closer Look at TabPFN v2" (2025):**
  - Post-hoc ensembling (PHE) runs TabPFN v2 several times under perturbations and aggregates the predictions. "Larger ensemble sizes yield better results", but "the relative performance gain from ensembling is limited". The medians read from their Fig. 9 are about 0.20% (2 members), 0.30% (4), 0.33% (8) and 0.34% (16) relative improvement.
  - Because v2 uses random feature tokens, it is "less sensitive to the arbitrary ordering of features", and permutation ensembling helps less than in TabPFN v1.
  - Adding fingerprint or polynomial features did not significantly help (Fig. 8).
  - Feature subsampling with bagging (TabPFN v2*, d′=500 features per subset) is mainly a scalability tool for d ≥ 2000. It reached the highest mean accuracy on 18 high-dimensional datasets.
  - [fetched, full PDF text] — [arXiv 2502.17361](https://arxiv.org/abs/2502.17361)
- The TabPFN v2 preprocessing pool includes quantile and power transforms, SVD features and category shuffling, which are applied per ensemble member. [fetched, same paper] — [arXiv 2502.17361](https://arxiv.org/abs/2502.17361); headline performance — [Nature 2025, PubMed](https://pubmed.ncbi.nlm.nih.gov/39780007/)
- **TabMDA** (Margeloiu, Bazaga, Simidjievski, Liò, Jamnik; ICML 2024 ICL workshop):
  - Method: uses the frozen TabPFN encoder to embed each sample multiple times under different, stratified-subsampled contexts ("in-context subsetting", ICS). The authors call this a *label-invariant* transformation that explores the in-context model's manifold. The embeddings then train any classifier.
  - Results: significant improvements across 5 standard classifiers. A third-party review reports up to +15%, largest on small datasets [secondary, unverified].
  - Limitations: context size must be tuned (random size beats full context but is slightly worse than a fixed, tuned size), and TabPFN must be available at inference. Code at github.com/adrianbzg/tabmda.
  - [fetched via search snippet] — [arXiv 2406.01805](https://arxiv.org/abs/2406.01805), [GitHub](https://github.com/adrianbzg/tabmda)
- TabPFN-2.5 (Prior Labs, 2025) technical report exists. Its ensembling defaults were not verified this session. — [arXiv 2511.08667](https://arxiv.org/abs/2511.08667)

### Inferences
- With a frozen TabPFN-3.5, input-space augmentation of the *query* (TTA) is likely to give only about 0.1–0.5%-level gains, comparable to seed noise. This matches the user's observation that augmentation differences sit within noise. Augmenting the *context* (which labeled and pseudo-labeled rows are included, via stratified subsets or ICS) is the lever with documented larger effects.
- Feature-permutation views, a natural strong view for TabPFN-based consistency, are nearly no-ops for v2+ by design (order invariance). They are therefore poor "strong" augmentations for FixMatch-style SSL on TabPFN.
- A cheap SSL-compatible option: treat different context subsets (ICS) as weak/strong views and measure prediction disagreement across them as an uncertainty signal for pseudo-label selection. This is inferred, not tested in the sources.

### Gaps
- No ablation found for TabPFN v2.5/3.x ensembling or TTA on regression/ordinal tasks specifically.
- No paper found on FixMatch-style consistency or pseudo-labeling with a frozen TabPFN using input augmentations.
- The Nature paper's own ensembling ablation was not retrieved.

---

## Q4. Theory: augmentation as regularization, affinity–diversity, label invariance

### Takeaway
Small input noise is provably equivalent (to first order) to Tikhonov/gradient-norm regularization (Bishop 1995). This supports the user's reading that off-manifold noise helps through smoothing rather than as a semantic augmentation. Gontijo-Lopes et al. show that augmentation utility is predicted by *jointly* high affinity (closeness to the data distribution) and diversity, not by either alone. Tabular data lacks known symmetries, so label invariance must be assumed or learned (TabMDA, TabEBM, C-Mixup all do this implicitly).

### Cited Findings
- **Bishop (1995), "Training with noise is equivalent to Tikhonov regularization"** (Neural Computation 7(1):108–116): for small noise variance, training with additive input noise is equivalent to adding a regularizer that penalizes the derivatives of the network output. [unverified: prior knowledge] — [DOI 10.1162/neco.1995.7.1.108](https://doi.org/10.1162/neco.1995.7.1.108)
- **Gontijo-Lopes, Smullin, Cubuk, Dyer (2020), "Affinity and Diversity: Quantifying Mechanisms of Data Augmentation"** (preprint) introduces two easy-to-compute measures. Augmentation performance "is predicted not by either of these alone but by jointly optimizing the two." Their definitions (from the paper body, unverified this session): affinity = the accuracy drop of a clean-trained model on augmented validation data; diversity = the final training loss under augmentation. [fetched abstract] — [arXiv 2002.08973](https://arxiv.org/abs/2002.08973)
- Tabular augmentation "typically underperforms for tabular data due to the lack of explicit symmetries in the input space" (the TabMDA motivation). [fetched via snippet] — [arXiv 2406.01805](https://arxiv.org/abs/2406.01805)
- Naive mixup on regression produces "arbitrarily incorrect labels"; label-similarity pairing provably lowers MSE. [fetched via snippet] — [arXiv 2210.05775](https://arxiv.org/abs/2210.05775)
- Generator fidelity is not the same as augmentation utility (TAP's "fidelity–utility gap"). [fetched] — [arXiv 2605.10315](https://arxiv.org/abs/2605.10315)

### Inferences
- In affinity–diversity terms: SCARF/zero-out/Gaussian noise are high-diversity, low-affinity (off-manifold). Block-Gibbs and k-NN conditional resampling are high-affinity but low-diversity. TabCutMix sits in between. The user's finding that all of them tie is consistent with each sitting at a different point on the same trade-off with similar net utility.
- For a frozen in-context learner there is no training loss to regularize, so the Bishop/Tikhonov mechanism does *not* transfer. Augmentation can affect TabPFN only through the context (what it conditions on) or through averaging predictions over perturbed queries (TTA = smoothing of the predictor). This predicts small effects, consistent with Q3.
- **Label-preserving for tabular**, in practice: (i) small noise when the target is smooth, (ii) class-conditional resampling or class-conditional generators (TabEBM, TabCutMix) for classification, (iii) target-band-conditional mixing for regression/ordinal (C-Mixup kernel). Marginal-replacement corruption is *not* label-preserving when relevant features are hit.

### Gaps
- The affinity/diversity definitions and Bishop's result were not re-read this session.
- No tabular-specific affinity–diversity measurement study was found.

---

## Q5. Learned / adaptive augmentation for tabular

### Takeaway
Learned tabular augmentation is sparse. The clearest 2026 example is TAP (learner-conditioned policy over diffusion inpainting, ICML 2026). Adjacent forms are curation-based selection (CLLM), class-conditional generators (TabEBM), and per-dataset search over augmentation and regularization cocktails (Kadra et al.). No AutoAugment-style policy search for tabular SSL views was found.

### Cited Findings
- TAP: a lightweight policy conditioned on the current learner steers diffusion inpainting toward samples that reduce held-out loss. Explicit gating and "conservative windowed commitment" decide when to inject them. Up to +15.6 pp accuracy / −32% RMSE under scarcity. [fetched] — [arXiv 2605.10315](https://arxiv.org/abs/2605.10315)
- CLLM curation: learning-dynamics-based filtering (confidence and aleatoric uncertainty) of LLM-generated rows. It improves every generator tested. [fetched via snippet] — [arXiv 2312.12112](https://arxiv.org/abs/2312.12112v3)
- TabEBM: class-conditional (one model per class) generation with TabPFN-derived energies. It is the only generator in that study that consistently beat no-augmentation across sample sizes. [fetched] — [arXiv 2409.16118](https://arxiv.org/html/2409.16118v3)
- Regularization cocktails: searching the augmentation/regularizer combination per dataset gives large MLP gains. [unverified: prior knowledge] — [arXiv 2106.11189](https://arxiv.org/abs/2106.11189)

### Inferences
- Given the user's null result across hand-designed views, a *selection/gating* step (keep an augmented or pseudo-labeled row only if it reduces held-out loss or agrees across TabPFN context subsets) is better supported by the 2024–2026 evidence than adding another hand-designed corruption.

### Gaps
- No adversarial feature-space augmentation paper for tabular SSL was verified this session.
- No AutoAugment/RandAugment-style tabular policy search with reported few-label results was found.
