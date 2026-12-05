# Semi-supervised learning with tabular foundation models and in-context learners (2024–2026)

Notes were compiled on 2026-11-27. "UNVERIFIED" means the claim comes only from a search snippet, a secondary source, or an abstract, and the full text was not read.

## Q1. LoopTabFM (arXiv 2506.15329): algorithm, results, code, follow-ups

### Takeaway
LoopTabFM re-runs TabPFN-v2 several times. Each run puts the labeled rows and the unlabeled rows, carrying their current soft pseudo-labels, into the context. It returns the loop with the lowest label-free "confidence risk". It was tested only on binary classification with 10 labeled and 10 unlabeled rows, where it improved average accuracy from 68.8% to 73.2%. No official code was found. Regression, multiclass, and ordinal tasks are not covered, which leaves room for an extension.

### Cited Findings
- **Paper:** Li, Chang, Kara, Liu, Roy-Chowdhury, Oymak, "When and How Unlabeled Data Provably Improve In-Context Learning". v1 June 2025, v2 Jan 23 2026. NeurIPS 2025. — [arXiv abs](https://arxiv.org/abs/2506.15329); [NeurIPS PDF](https://papers.nips.cc/paper_files/paper/2025/file/2dea235ca617af4afe4e1ac50d1d19ba-Paper-Conference.pdf)
- **Theory:**
  - One-layer linear attention recovers the supervised estimator but cannot use unlabeled data.
  - Multilayer or looped transformers implicitly compute polynomials in XᵀX applied to Xᵀy, with missing labels set to 0. These are linked to EM-style iterative pseudo-labeling.
  - The polynomial degree grows exponentially with depth, so a few loops are enough.
  - [arXiv abs](https://arxiv.org/abs/2506.15329)
- **Algorithm 1, "Looping Tabular FM with Soft Pseudo-labels and Risk-aware Updates":** — [arXiv HTML v2](https://arxiv.org/html/2506.15329v2)
  - Loop-0 runs TabPFN-v2 on the labeled data only and scores the unlabeled rows.
  - For k = 1..K, it builds the context D_lab ∪ D_unlab, using true labels for labeled rows and the current soft labels for unlabeled rows. TabPFN-v2 is re-run and the unlabeled rows are re-scored.
  - Soft labels are scalar model outputs in the ±1 binary coding, put directly into the label column.
- **Selection and stopping:** — [arXiv HTML v2](https://arxiv.org/html/2506.15329v2)
  - The "validation risk" is the average, over unlabeled rows, of each soft label's distance to the nearest of ±1. It uses no ground-truth labels and rewards confident predictions.
  - There is no early stopping. All K loops run, and the risk only chooses which loop to return.
  - K is at most 5.
- **Setup:** — [arXiv HTML v2](https://arxiv.org/html/2506.15329v2)
  - 17 binary OpenML datasets from the Hollmann et al. 2025 benchmark, with 4 to 308 features and 690 to 5,832 rows.
  - Each split uses 10 labeled and 10 unlabeled rows, with 80% of the data as test.
  - Results average 100 random splits.
- **Results (mean test accuracy):** — [arXiv HTML v2](https://arxiv.org/html/2506.15329v2)
  - By loop: Loop-0 68.84, L1 70.76, L2 72.35, L3 72.96, L4 73.24, L5 73.21. The relative gain is +6.35%.
  - Best datasets: OpenML 1464 went from 60.46 to 72.18 (+19.4% relative), and 1049 from 72.00 to 81.40.
  - Declines: dataset 31 (−1.68%) and 40900 (−0.28%).
  - Most of the gain comes in the first two loops.
- **Scope:**
  - No empirical comparison against other SSL baselines (self-training, FixMatch, GBDT) was found in the text.
  - The theory and experiments cover binary classification only. Regression and multiclass are not covered.
  - No official code or GitHub link appears on the arXiv page or in the full HTML.
  - [arXiv HTML v2](https://arxiv.org/html/2506.15329v2); [arXiv abs](https://arxiv.org/abs/2506.15329)
- **Papers citing it (Semantic Scholar, retrieved 2026-11-27):** — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2506.15329/citations?fields=title,year,externalIds,venue&limit=100)
  - "Test-Time Compute for Tabular Foundation Models" (arXiv 2610.12005)
  - "Unlabeled Data Can Provably Enhance In-Context Learning of Transformers" (arXiv 2601.10058)
  - "In-Context Semi-Supervised Learning" (arXiv 2512.15934)
  - TabDPT (arXiv 2410.18164)
  - "Characterizing the Separability Gap in PFNs" (arXiv 2610.14989)
  - arXiv 2604.11613
  - arXiv 2510.19797
- **arXiv 2601.10058 (Liu & Yang, listed as NeurIPS 2025):**
  - The prompt holds a few labeled examples plus a block of unlabeled inputs.
  - Under chain-of-thought prompting, a multi-layer transformer can emulate EM for multi-class linear classification, and it can be trained with teacher forcing.
  - The arXiv page does not say whether tabular or TabPFN experiments are included.
  - [arXiv](https://arxiv.org/abs/2601.10058)
- **IC-SSL (arXiv 2512.15934, Fan et al., Dec 2025):** Transformers use the unlabeled context to build a context-dependent representation that "markedly improves performance in low-label regimes". The abstract does not mention tabular data or TabPFN. — [arXiv](https://arxiv.org/abs/2512.15934)

### Inferences
- **Open extensions for the thesis:**
  - Multiclass soft labels, for example a probability-weighted class, expected class, or the argmax with a confidence filter.
  - Regression soft labels, for example the predictive mean or median, with confidence taken from quantile width.
  - Ordinal labels, for example the expected level.
- The ±1-distance selection rule does not carry over directly. Natural replacements are prediction entropy (classification) and predictive variance or interval width from `output_type="quantiles"` (regression).
- Label budgets differ:
  - The paper uses 10 labels. The user's 1% split gives about 36 labels on NHANES, about 60 on Pen Digits, and about 150 on Superconductivity.
  - Gains from looping probably shrink as the number of labels grows. This is consistent with the small self-training gains under Q4.

### Gaps
- No official LoopTabFM code was found.
- Ablations were not read: hard vs. soft labels, and the number of unlabeled rows above 10. The second half of the HTML is the appendix, and Section 5 details may be incomplete.
- No independent replication was found.

## Q2. Other ways to use unlabeled or test rows with TFMs: transductive ICL, test-time training (TTT), retrieval, pseudo-labeling, active ICL

### Takeaway
Direct TFM-SSL methods are rare. Most related work does one of three things:
- adapts the model at test time (TTT, DiagScale, DistPFN posterior adjustment),
- chooses the context (LoCalPFN kNN, LUCoS, attention-guided retrieval, active ICL),
- or gives theory for unlabeled ICL.

Hard pseudo-label self-training on frozen TabPFN-3 and TabICL v2 adds about +0.002 balanced accuracy.

### Cited Findings
- **TTT on TabPFN v2 (arXiv 2503.11842, 2025):** Gradient-based test-time training reduces the number of samples needed for tabular classification by about 5×. — [arXiv](https://arxiv.org/html/2503.11842)
- **Test-Time Compute for TFMs (Ning et al., arXiv 2610.12005, Oct 2026):** — [arXiv](https://arxiv.org/abs/2610.12005)
  - Tested on TabArena with TabPFN-3 and other TFMs.
  - DiagScale is a diagonal rescaling of query-key similarity that trains 0.003–0.03% of parameters and matches full fine-tuning.
  - Greedy selection over a pool of 96 configurations cuts error by 2.4% relative. Uniform averaging of the pool hurts.
  - Attention-guided retrieval helps TabPFN-3 on some large tables. Context expansion gives no consistent gain.
  - A search snippet says scoring and clustering in this paper access the unlabeled query batch. UNVERIFIED in the full text.
- **DistPFN (arXiv 2605.04363, May 2026):** — [arXiv](https://arxiv.org/abs/2605.04363)
  - A test-time posterior adjustment of TabPFN under label shift. It uses the posterior/prior ratio and makes no parameter updates.
  - The paper notes that TabPFN conditions on the labeled training set and the unlabeled test set.
- **PUICL (arXiv 2605.05591):** — [arXiv](https://arxiv.org/html/2605.05591)
  - TabPFN imputes unobserved labels with the mean of the training labels. This is harmless for supervised ICL but poor for PU learning.
  - The authors build a TabPFN-style positive-unlabeled model that beats four PU baselines in AUC and accuracy on 20 semi-synthetic benchmarks.
- **LoCalPFN (Thomas et al., NeurIPS 2024):** — [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/c40daf14d7a6469e65116507c21faeb7-Paper-Conference.pdf); [arXiv 2406.05207](https://arxiv.org/pdf/2406.05207)
  - It retrieves the kNN context per query and fine-tunes TabPFN end-to-end on the retrieved neighborhoods. This is for classification.
  - Joint training matters: applying kNN to an already fine-tuned model hurts.
  - A third-party summary gives IQM AUC 0.968 (LoCalPFN) vs. 0.955 (TabPFN-kNN) on medium and large data. UNVERIFIED. — [Liner review](https://liner.com/review/retrieval-finetuning-for-incontext-tabular-models)
- **LUCoS (Ipas et al., arXiv 2605.27254, May 2026):** — [arXiv](https://arxiv.org/abs/2605.27254)
  - A cold-start choice of which rows to label as TFM context.
  - It selects representative medoids in the embedding space of an unsupervised PFN, not in raw feature space.
  - Raw-feature selection falls below random on most datasets as the budget grows.
  - Tested on 67 OpenML-CC18 datasets at 6 low-label budgets, it ranks first in mean AUC, ACC, and F1.
  - Coverage drives the gain at small budgets, and representation quality drives it at larger budgets.
  - No code link was found.
- **Tab-AICL, active ICL (Treerath & Pittorino, arXiv 2603.27385, Mar 2026):** — [arXiv](https://arxiv.org/abs/2603.27385)
  - It optimizes the labeled context, not the model weights.
  - Acquisition rules: TabPFN-Margin, Coreset, Hybrid, and Proxy-Hybrid (a linear proxy shortlists, then TabPFN selects).
  - It beats CatBoost-Margin and XGBoost-Margin on normalized AULC up to 100 labels on 20 classification benchmarks.
  - No code link was found.
- **TabDPT (arXiv 2410.18164):** — [arXiv](https://arxiv.org/html/2410.18164v3)
  - Pretrained on real tables with self-supervised learning and retrieval.
  - A search snippet says it has a semi-supervised variant that uses pseudo-labels and beats STUNT on 5 of 7 datasets. UNVERIFIED.
- **Independent benchmark (dansuissa/tabular-foundation-ssl, GitHub, not peer-reviewed):** — [GitHub](https://github.com/dansuissa/tabular-foundation-ssl)
  - Setup: 10 OpenML classification datasets, 50/100/250/500 labels, 3 seeds, an inductive protocol, and balanced accuracy.
  - Top four (mean balanced accuracy): TabICL v2 self-training 0.745, frozen TabICL v2 0.743, TabPFN-3 self-training 0.741, frozen TabPFN-3 0.739.
  - Best non-TFM: CatBoost 0.722. SSLAE 0.690, SCARF 0.687, label spreading 0.676, unlabeled retrieval attention 0.668, MLP 0.563.
  - Self-training is validation-guarded and class-balanced with hard pseudo-labels. It usually falls back to the frozen prediction.
- **Older self-training, relevant for GBDT baselines:** "Revisiting Self-Training with Regularized Pseudo-Labeling" ([arXiv 2302.14013](https://arxiv.org/pdf/2302.14013)) and CAST ([arXiv 2310.06380](https://arxiv.org/pdf/2310.06380)).

### Inferences
- The user found that distilling into an MLP gives about 0 gain, and the independent benchmark found +0.002 for self-training. Together they suggest the cheap SSL levers left are context-level, not model-level:
  - which rows enter the context (LUCoS, Tab-AICL, retrieval),
  - and how unlabeled rows and soft labels are represented there (LoopTabFM).
- Combinations not found in the literature:
  - soft-label looping combined with kNN retrieval of unlabeled neighbors per query,
  - looping with an entropy- or variance-based selection rule for multiclass and regression,
  - DiagScale-style few-parameter TTT trained on a consistency or entropy loss over unlabeled rows.

### Gaps
- MixturePFN and TabDPT retrieval details were not looked up in this pass.
- No paper was found that uses TabPFN embeddings with label propagation or a kNN graph for SSL. The only related result is label spreading on raw features in the GitHub benchmark.
- No paper was found on entropy-minimization or consistency fine-tuning of TabPFN with unlabeled rows.
- Whether 2610.12005 uses the unlabeled query batch transductively is unverified.

## Q3. Model capabilities and APIs

### Takeaway
TabPFN-3.5 is the default in `tabpfn`:
- one checkpoint for classification and regression, up to 1M rows and 20k features;
- official fine-tuning classes (`FinetunedTabPFNClassifier` and `FinetunedTabPFNRegressor`) and regression quantile, "main", and "full" outputs;
- embeddings through tabpfn-extensions.

TabICLv2 (ICML 2026) is fully open, supports regression, and has fine-tuning classes. No TFM supports ordinal targets natively.

### Cited Findings
- **TabPFN package (GitHub README):** — [GitHub](https://github.com/PriorLabs/TabPFN)
  - The default is TabPFN-3.5, one multitask checkpoint behind `TabPFNClassifier` and `TabPFNRegressor`.
  - Versions: v2, v2.5, v2.6, v3, v3.5, and v3.5-fast, selected with `ModelVersion` or `TABPFN_MODEL_VERSION`.
  - TabPFN-3.5 and 3.5-Fast accept up to 1,000,000 rows and 20,000 features. On CPU the limit is 5,000 samples.
  - No class limit is stated. The `many_class` extension handles problems beyond the built-in limit.
  - Code is Apache-2.0. Weights for 2.5 through 3.5 are non-commercial.
  - `fit_mode="fit_with_cache"` reuses the training-set representation across repeated `predict` calls.
  - tabpfn-extensions provides `embeddings`, `unsupervised` (outlier detection and synthetic data), `interpretability`, and `many_class`.
- **TabPFN-3.5 release:** — [Prior Labs report](https://priorlabs.ai/technical-reports/tabpfn-3-5); [arXiv 2609.17895](https://arxiv.org/pdf/2609.17895)
  - Released 2026-09-15 in four variants: Base, Plus (text), Fast (about 6× faster), and Thinking (more compute, about +44 Elo on TabArena).
  - It ranks first on TabArena and BeyondArena.
  - About 220M parameters, up from 53M for TabPFN-3 classification. This figure is from a secondary source. — [MarkTechPost](https://www.marktechpost.com/2026/09/15/prior-labs-releases-tabpfn-3-5-a-tabular-foundation-model-that-beats-the-winning-otto-kaggle-solution-with-default-settings/)
- **TabPFN-3 technical report:** — [arXiv 2605.13986](https://arxiv.org/pdf/2605.13986)
- **Fine-tuning:** — [Prior Labs docs](https://docs.priorlabs.ai/capabilities/fine-tuning)
  - `tabpfn.finetuning.FinetunedTabPFNClassifier` and `FinetunedTabPFNRegressor` take a device, epoch count, and learning rate.
  - 10–30 epochs is the suggested starting range. Multi-GPU uses DDP via torchrun.
  - The example is `examples/finetune_classifier.py`.
  - "On Finetuning Tabular Foundation Models" finds full fine-tuning the most practical option for TabPFNv2 in time and effectiveness. — [arXiv 2506.08982](https://arxiv.org/abs/2506.08982v1)
- **Regression outputs:** — [Prior Labs docs](https://docs.priorlabs.ai/capabilities/regression)
  - `predict(output_type=...)` accepts "quantiles" with a list of levels, such as [0.1, 0.5, 0.9].
  - "main" returns mean, median, mode, and quantiles. "full" adds the raw logits and the criterion object, the bar distribution.
  - The hosted TabPFN-3.5-Thinking supports only point predictions, medians, and quantiles.
- **Scoring-rule fine-tuning for regression (arXiv 2603.08206, Mar 2026):** Compares RealTabPFN-2.5 and TabICLv2 on 20 OpenML regression datasets, and fine-tunes RealTabPFN-2.5. — [arXiv](https://arxiv.org/pdf/2603.08206)
- **TabICLv2 (arXiv 2602.11139, ICML 2026, PMLR v306):** — [arXiv](https://arxiv.org/html/2602.11139); [PMLR](https://proceedings.mlr.press/v306/qu26a.html); [GitHub soda-inria/tabicl](https://github.com/soda-inria/tabicl)
  - Classification and regression. It beats RealTabPFN-2.5 on TabArena and TALENT without tuning.
  - Weights are open, with a regressor checkpoint dated 2026-02-12.
  - `FinetunedTabICLRegressor` uses pinball loss on quantiles, with the `alphas` parameter. — [TabICL tutorial](https://tabicl.readthedocs.io/en/stable/_sources/tutorials/finetune_regressor.rst.txt)
- **TFM-Retouche (arXiv 2605.06047):** A lightweight input-space adapter that works with any TFM. TabICLv2-Retouche tops TabArena-Lite. — [arXiv](https://arxiv.org/html/2605.06047)
- **Other models:** — [MDPI review](https://www.mdpi.com/2504-4990/8/8/244); [awesome-TFM list](https://github.com/loevlie/awesome-tabular-foundation-models)
  - Mitra (NeurIPS 2025, Amazon) studies mixtures of synthetic priors. A Mitra-v2 technical report exists. — [arXiv 2609.04540](https://arxiv.org/pdf/2609.04540)
  - LimiX models a table as a joint distribution over variables and missingness, covering classification, regression, imputation, and generation. Its weights are for academic use only, and a LimiX-2 exists.
  - TabDPT is pretrained on real tables with SSL and retrieval.
  - ConTextTab is a semantics-aware ICL model, state of the art on the CARTE benchmark, with restricted pretraining data.
  - CARTE (ICML 2024) builds a graph from column names and cells.
  - Mitra and TabDPT are Apache-2.0.
- **TabTune:** A library that lists fine-tuning modes for Mitra, TabDPT, ConTextTab, and LimiX. — [PyPI tabtune](https://pypi.org/project/tabtune/)
- **Other 2026 TFMs found but not examined:**
  - Xiaomi-TabLDM — [arXiv 2609.03880](https://arxiv.org/pdf/2609.03880)
  - FlexTab — [arXiv 2606.30336](https://arxiv.org/pdf/2606.30336)

### Inferences
- **Cheap to fine-tune on a T4:**
  - TabPFN through the official fine-tuning classes, at small n.
  - TabICLv2 through the `FinetunedTabICL*` classes.
  - DiagScale- or Retouche-style adapters, which train very few parameters.
- **Ordinal:**
  - No TFM was found with a native ordinal head.
  - Workable options are the classifier with expected-value or threshold decoding, or the regressor on level indices with rounding, using quantiles for confidence.
- **Usable for soft-label loops on regression:** the `output_type="full"` bar distribution and quantiles.

### Gaps
- Exact TabPFN-3.5 class limit (classic TabPFN is 10). Not found in the README.
- The method name and API of the core embeddings function, for example `get_embeddings`. Not confirmed.
- Whether Mitra, LimiX, ConTextTab, and CARTE support regression or fine-tuning. Unverified beyond the review snippets.
- Whether TabPFN-3.5 weights can be used on Kaggle. The secondary source says yes for research and Kaggle. UNVERIFIED with the license text.

## Q4. Reported few-label results (≤500 labels): TFMs vs. GBDT and SSL

### Takeaway
At 50–500 labels, frozen TFMs beat GBDT and every deep or graph SSL baseline tested. TFM self-training adds very little. Explicit unlabeled-in-context looping helps most at about 10 labels.

### Cited Findings
- **50–500 labels, 10 OpenML classification datasets (balanced accuracy):** — [GitHub benchmark](https://github.com/dansuissa/tabular-foundation-ssl)
  - Frozen TabICL v2 0.743 and frozen TabPFN-3 0.739.
  - CatBoost 0.722, SSLAE 0.690, SCARF 0.687, label spreading 0.676, MLP 0.563.
  - A TFM variant wins 31 of 40 cells.
- **10 labels + 10 unlabeled, binary:** LoopTabFM improves accuracy from 68.84 to 73.24. — [arXiv HTML](https://arxiv.org/html/2506.15329v2)
- **Active learning up to 100 labels:** Tab-AICL beats CatBoost and XGBoost margin sampling on normalized AULC. — [arXiv](https://arxiv.org/abs/2603.27385)
- **Low-label context selection:** LUCoS ranks first among selectors on 67 CC18 datasets. — [arXiv](https://arxiv.org/abs/2605.27254)
- **TTT:** Reduces the sample requirement of TabPFN v2 by about 5×. — [arXiv](https://arxiv.org/html/2503.11842)
- **Medical data:** An MDPI cancer study compares semi-supervised and self-supervised learning with TabPFN v2. It did not use TabPFN as the base for self-training. — [MDPI Cancers](https://www.mdpi.com/2072-6694/18/22/3701)

### Inferences
- The user's finding that TabPFN-3.5 alone beats RankUp and SSR-RCUS matches the field.
- Reviewers will probably ask for the frozen TFM as the baseline. A new method should show gains over frozen TabPFN-3.5, not over deep SSL.

### Gaps
- No ≤500-label regression or ordinal results comparing TFMs with SSL were found. That would be a contribution of the user's thesis.
- No peer-reviewed benchmark of TFM SSL was found. The GitHub benchmark is not peer-reviewed and covers classification only.
