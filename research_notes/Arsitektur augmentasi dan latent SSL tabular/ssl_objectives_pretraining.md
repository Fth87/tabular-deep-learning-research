# SSL Objectives, Self-Supervised Pretraining and TFM Distillation for Few-Label Tabular Data (2020–2026)

Scope: what semi-supervised objectives and self-supervised pretraining methods can add on top of a frozen TabPFN-3.5 baseline. The tasks are NHANES ordinal (QWK), Pen Digits (macro-F1) and Superconductivity regression (MSE), at 1%, 10% and 30% labels on Kaggle T4. SSL using TFMs as the learner (LoopTabFM, cross-fitting, graph refinement) is covered in `reports/Metode SSL baru berbasis TabPFN.md` and is not repeated here.

Verification legend. **[fetched]** means the claim was read from the source page in this session (2026-11-27). **[search-snippet]** means it comes from a search-result summary only, not the full text. **[prior knowledge, not re-fetched]** means the URL and claim come from background knowledge of a well-known paper, and the specific numbers were not re-checked.

---

## Q1. Modern SSL objectives (FixMatch family, teachers, self-training) and what changes for tabular data

### Takeaway
The FixMatch-family improvements (FlexMatch, FreeMatch, SoftMatch, SimMatch) were developed and benchmarked on image, text and audio data. The USB benchmark has no tabular tasks, so their reported ranking does not carry over to tables. For tables, the hard part is designing the strong augmentation, not the thresholding rule, and there is little evidence that any FixMatch variant beats a strong supervised baseline on tabular data.

### Cited Findings
- FixMatch keeps pseudo-labels from weakly-augmented unlabeled inputs only when confidence is above a threshold, and trains the strongly-augmented view to predict them. It reports about 88.6% CIFAR-10 accuracy with 40 labels. [search-snippet] — [FixMatch](https://arxiv.org/abs/2001.07685)
- FlexMatch (curriculum pseudo-labeling with class-wise thresholds), FreeMatch (self-adaptive global and local thresholds plus a fairness term), SoftMatch (soft truncated-Gaussian sample weighting that trades quantity against quality), SimMatch and SimMatchV2 (semantic plus instance similarity, graph consistency), and DoubleMatch (adds self-supervised feature consistency to FixMatch). [prior knowledge, not re-fetched] — [FlexMatch](https://arxiv.org/abs/2110.08263), [FreeMatch](https://arxiv.org/abs/2205.07246), [SoftMatch](https://arxiv.org/abs/2301.10921), [SimMatch](https://arxiv.org/abs/2203.06915), [SimMatchV2](https://arxiv.org/abs/2308.06692), [DoubleMatch](https://arxiv.org/abs/2205.05575)
- Mean Teacher (EMA teacher plus consistency), Noisy Student (iterative self-training with an equal or larger noised student), Meta Pseudo Labels (the teacher is updated from student feedback on labeled data), and Debiased Self-Training (separates pseudo-label generation from use with a separate head, plus a worst-case bias correction). [prior knowledge, not re-fetched] — [Mean Teacher](https://arxiv.org/abs/1703.01780), [Noisy Student](https://arxiv.org/abs/1911.04252), [MPL](https://arxiv.org/abs/2003.10580), [DST](https://arxiv.org/abs/2202.07136)
- USB (NeurIPS 2022 Datasets and Benchmarks) has 15 classification tasks across CV, NLP and audio. **There are no tabular tasks.** [search-snippet] — [USB](https://arxiv.org/abs/2208.07204); the codebase implements FixMatch, FreeMatch, SoftMatch, DeFixMatch and others — [PyTorch USB tutorial](https://pytorch.org/tutorials/advanced/usb_semisup_learn.html)
- An independent Chalmers study ranked FreeMatch, SimMatch and SoftMatch as the top three by error rate. It found FreeMatch best across data types with few labels and SoftMatch best for text. [search-snippet] (non-tabular; thesis-level source) — [Chalmers report](https://research.chalmers.se/publication/544964/file/544964_Fulltext.pdf)
- For tabular data, confidence-based pseudo-labeling gives little assurance that pseudo-labels lie in high-density regions. Kim et al. propose a regularized, density-aware pseudo-labeling for tabular self-training. [search-snippet] — [arXiv 2302.14013](https://arxiv.org/abs/2302.14013)
- In the TabTransformer paper's semi-supervised evaluation, pseudo-labeled GBDT scored below the mean of the compared models. [search-snippet] — [TabTransformer](https://arxiv.org/abs/2012.06678)
- Search found no peer-reviewed benchmark that compares FixMatch-family methods against GBDT or TFMs on few-label tabular data. A LinkedIn post describes a 25-method, 10-OpenML-dataset benchmark (50–500 labels) that includes TFMs and reports that "plain pseudo-labeling is no cure-all." **Unverified: no paper found.** — [LinkedIn profile](https://fr.linkedin.com/in/sarah-suissa)

### Inferences
- The thresholding schedule (FixMatch → FreeMatch → SoftMatch) is a second-order knob. The user's own FreeMatch-style threshold did not beat RankUp, which fits this: on tables the bottleneck is the quality of the strong-view perturbation (masking, swap noise, CutMix of features) and the calibration of the teacher.
- When the base learner is a frozen TabPFN-3.5, its in-context posterior is already a well-calibrated teacher. Mean Teacher, EMA and MPL mainly exist to produce a stable teacher, so they add little; they help only if a trainable student is added. Of this family, SoftMatch-style soft weighting and DST-style decoupled pseudo-label heads are the parts most worth carrying over, because they handle pseudo-label noise without a hard threshold. This is useful for ordinal and regression targets, where "confidence" is poorly defined.

### Gaps
- Exact USB error-rate tables for FreeMatch, SoftMatch and SimMatchV2 were not retrieved.
- No source found that runs FixMatch-family methods on top of a TFM backbone for tabular data.

---

## Q2. Self-supervised pretraining for tabular data and whether it beats GBDT or TFMs at few labels

### Takeaway
Tabular self-supervised pretraining (VIME, SCARF, SubTab, SAINT, binning, T-JEPA) reliably helps **MLPs and other deep models relative to training them from scratch**. The most recent independent evaluation (2026) finds the gains are high-variance and not significant against random forest at 1–20% labels. No found source shows any of these methods beating TabPFN-class models in few-label settings.

### Cited Findings
- **Rubachev et al. 2022:** Pretraining significantly improves tabular DL and often makes it better than GBDTs. Self-prediction (masked or reconstruction) objectives are comparable to contrastive ones. **Target-aware** pretraining objectives (using labels during pretraining) help downstream performance. The largest gains are for plain MLPs. Evaluated on 11 mid-to-large datasets, not few-label. [search-snippet] — [arXiv 2207.03208](https://arxiv.org/abs/2207.03208)
- **SCARF:** Contrastive learning with random feature corruption (replace features with draws from their marginals), evaluated on the 72 OpenML-CC18 datasets, with gains in a semi-supervised setting. [search-snippet] — [SCARF](https://arxiv.org/abs/2106.15147)
- **Binning as a pretext task (Lee et al., ICML 2024):** Reconstruct per-feature quantile-bin indices (orders or classes) instead of raw values. It standardizes heterogeneous features, groups similar values and keeps order information. Tested on 25 datasets with MLP, FT-Transformer and T2G-Former, with gains both as a standalone unsupervised representation and as pretraining before fine-tuning. Code: kyungeun-lee/tabularbinning. [search-snippet] — [PMLR](https://proceedings.mlr.press/v235/lee24v.html), [arXiv 2405.07414](https://arxiv.org/abs/2405.07414)
- **T-JEPA (Thimonier et al., ICLR 2025):** Augmentation-free. It predicts the latent embedding of one feature subset from another subset of the same row, with context and target encoders plus a predictor, and adds "regularization tokens" that are critical to avoid collapse. It improves over raw-feature training for classification and regression, and some pretrained deep models match or beat GBDT. [search-snippet] — [arXiv 2410.05016](https://arxiv.org/abs/2410.05016), [ICLR 2025 poster](https://iclr.cc/virtual/2025/poster/28793). Follow-up work on JEPA collapse dynamics uses linear "Tabular-JEPA" variants — [arXiv 2610.02344](https://arxiv.org/abs/2610.02344) [search-snippet].
- **Mazrouei 2026, "When Does Self-Supervised Pretraining Help Tabular Models?":** Mask-and-recover, simplified VIME, SCARF and SubTab with the same encoder, at 1/5/10/20% labels over 14 tasks. At 10% labels, random forest averaged 0.9015 AUC and SSL about 0.8954. The gain over scratch training is not significant (Wilcoxon p = 0.626; Holm-adjusted p = 1.0). SSL methods do not differ significantly from each other. SSL more often **hurts** on datasets with native numeric missingness, and only helps (non-significantly) under injected test-time missingness. Single-seed and single-author, with no GBDT or TabPFN baseline. [fetched] — [arXiv 2608.24381](https://arxiv.org/abs/2608.24381)
- **SeBA (2026):** Semi-supervised few-shot tabular learning without augmentations. It splits columns into two complementary views and aligns one view's representation to the other's nearest-neighbour structure, claiming SOTA "in the majority of cases." It argues that weak few-shot SSL performance is not inherent to tabular data. Baselines (STUNT, TabPFN or others) are not visible on the abstract page. [fetched] — [arXiv 2605.08519](https://arxiv.org/abs/2605.08519)
- **STUNT:** Meta-learns a ProtoNet on self-generated tasks (pseudo-labels from clustering random column subsets) using only unlabeled data, and is strong at very few shots. [search-snippet, via the SeBA description] — [STUNT](https://arxiv.org/abs/2303.00918)
- **TabDPT:** A TFM trained with column-masking self-supervision plus retrieval. With minimal semi-supervised changes it outperforms specialized baselines on 10-shot classification. [search-snippet] — [arXiv 2410.18164](https://arxiv.org/abs/2410.18164)
- A Nov 2025 preprint reports that simple self-supervised pretraining on a *single* real table transfers surprisingly well across heterogeneous benchmarks. [search-snippet] — [arXiv 2511.09665](https://arxiv.org/abs/2511.09665)
- VIME (mask-vector estimation plus feature reconstruction, NeurIPS 2020), SubTab (feature-subset reconstruction, NeurIPS 2021), SAINT (row and column attention plus contrastive and denoising pretraining), TabTransformer (column-embedding transformer plus MLM or RTD pretraining), ReMasker (masked autoencoding for imputation). [prior knowledge, not re-fetched] — [VIME code](https://github.com/jsyoon0823/VIME), [SubTab](https://arxiv.org/abs/2110.04361), [SAINT](https://arxiv.org/abs/2106.01342), [TabTransformer](https://arxiv.org/abs/2012.06678), [ReMasker](https://arxiv.org/abs/2309.13793)

### Inferences
- This matches the user's result that VIME, SSLAE, GFTab and STUNT lost to RankUp, and RankUp lost to TabPFN. Self-supervised pretraining raises the *student* (an MLP) but does not close the gap to a TFM that already encodes a strong prior.
- If pretraining is used at all, the candidates with the best evidence are:
  - **binning-pretext**: cheap, order-preserving, and fits ordinal and regression targets well.
  - **target-aware pretraining (Rubachev)**: the labels can be TabPFN pseudo-labels, which makes it distillation in disguise.
  - **T-JEPA or SeBA-style augmentation-free objectives**: these avoid the "augmentation corrupts semantics" problem.

  All three fit 6–15k rows on a T4.
- Contrastive learning on frozen TFM embeddings is not supported by any found paper. Treat it as speculative.

### Gaps
- MET (Majmundar et al., masked encoding transformer): URL and results not verified this session.
- No found study pits SCARF, binning or T-JEPA against TabPFN-v2+ at 1–30% labels. SeBA's TabPFN comparison (if any) was not readable from the abstract.
- Nothing found on "contrastive with TFM embeddings" as a pretraining objective.

---

## Q3. Knowledge distillation from tabular foundation models with unlabeled or synthetic data; when the student beats the teacher

### Takeaway
2026 distillation papers agree on two points. Students recover most of a TFM teacher's accuracy, and they clearly beat supervised-only students. On average, students **do not beat** the teacher: in Jeong et al. (Oct 2026) the best distilled student is about 147 Elo below TabPFN-3. Per-dataset wins happen only in low-dimensional cases. So "distill then self-train" is a way to make a cheaper or more deployable model, not a way to beat frozen TabPFN-3.5.

### Cited Findings
- **Jeong, Lee, Lee, Yoo 2026, "Distillation of Tabular Foundation Models into Efficient Predictors" (arXiv 2610.01435)** [fetched]:
  - **Setup.** Teachers are TabPFN v3 and TabICL v2. Students are TabM and XGBoost with default hyperparameters. The recipe uses the full labeled training set as teacher context and trains students **only on teacher predictions** for real rows plus **synthetic CutMix queries**: each feature is copied from one of two random real rows, with a synthetic:real ratio of 2:1. CutMix beat Mixup, FullMix and Gaussian Perturb in Elo for all four teacher–student pairs. — [abs](https://arxiv.org/abs/2610.01435), [html](https://arxiv.org/html/2610.01435v1)
  - **Teacher targets.** Full-context, teacher-only targets beat the best out-of-fold/hard-label mix (α = 0.6) by 22.8–43.0 Elo. — [html](https://arxiv.org/html/2610.01435v1)
  - **Student vs teacher.** Elo: TabPFN v3 1657.8, TabICL v2 1582.7, TabPFN v3→TabM 1510.7, TabICL v2→TabM 1483.0, TabPFN v3→XGB 1457.8. The median relative error increase over the teacher is 1.72–2.76%. Distillation recovers 67.9–70.9% of the teacher–student gap. Students beat tuned and ensembled supervised students by 56.7–97.9 Elo. On TALENT, students beat default students on 236–258 of 300 datasets. — [html](https://arxiv.org/html/2610.01435v1)
  - **Regression.** Gains are smaller: median RMSE reduction over the supervised student is 1.44–3.49%, versus 5.8–9.8% for classification. — [html](https://arxiv.org/html/2610.01435v1)
  - **Few-label or small-n regimes were not evaluated.** — [html](https://arxiv.org/html/2610.01435v1)
- **Tanna et al. (Lexsi Labs) 2026 (arXiv 2605.18654)**, 153 classification datasets, single seed [fetched]:
  - **Setup.** Teachers are TabICLv2, TabPFNv2.6, LimiX and OrionMSP, distilled into XGBoost, CatBoost, LightGBM or an MLP with a Hinton KL plus CE loss (α = 0.7). **Out-of-fold teacher labels are "essential"**: an in-context teacher scoring rows it holds in context gives near one-hot outputs. — [arXiv 2605.18654](https://arxiv.org/html/2605.18654v1)
  - **Results.** TabICLv2→XGBoost reaches 0.882 AUC, against 0.908 for the teacher and 0.876 for CatBoost. The student beats the teacher only on some low-dimensional datasets (cmc: 0.774 vs 0.766; kc2: 0.768 vs 0.763). On internet-ads (1,558 features) it scores 0.950 against the teacher's 0.972. — [arXiv 2605.18654](https://arxiv.org/html/2605.18654v1)
  - **Conflict on teacher targets.** Jeong et al. find full-context targets better than OOF, while Tanna et al. call OOF essential. The setups differ: Jeong uses teacher-only targets plus synthetic queries, while Tanna uses a KL+CE mix and no synthetic data. The full-context vs OOF choice is unresolved.
- **Lexsi Labs healthcare distillation benchmark** (19 datasets): tree students give the best balance of accuracy, calibration and fairness, and MLP distillation helps less consistently. [search-snippet] — [arXiv 2605.18702](https://arxiv.org/abs/2605.18702)
- **TabPFN-2.5 report:** A proprietary "distillation engine" (TabPFN-as-MLP/TreeEns) turns TabPFN-2.5 into a compact MLP or tree ensemble that keeps "most of its accuracy." The retention numbers were not retrieved. [search-snippet] — [arXiv 2511.08667](https://arxiv.org/abs/2511.08667), [Prior Labs report](https://priorlabs.ai/technical-reports/tabpfn-2-5-model-report)
- **TabPFN-3 report:** The distilled artifacts run on CPU in under a millisecond and keep most of the predictive performance on the dataset they were distilled for. [search-snippet] — [arXiv 2605.13986](https://arxiv.org/abs/2605.13986)
- **TabDistill (Dissanayake & Dutta):** Distils transformer few-shot tabular predictors (TabPFN or T0pp-style LLMs) into neural nets for few-shot classification. Method details and numbers could not be read (PDF binary). [fetched metadata only] — [arXiv 2511.05704](https://arxiv.org/abs/2511.05704)
- **In-context data distillation with TabPFN** (distils the *context*, not the model). [search-snippet] — [arXiv 2402.06971](https://arxiv.org/abs/2402.06971)
- **When a student beats its teacher (vision evidence):**
  - Noisy Student beats its teacher by using an equal or larger student plus input, dropout and stochastic-depth noise plus more data, over several iterations.
  - Born-again networks: same-architecture students outperform their teachers via dark knowledge.

  [prior knowledge, not re-fetched] — [Noisy Student](https://arxiv.org/abs/1911.04252), [Born-Again Networks](https://arxiv.org/abs/1805.04770)
- MetaTree: no tabular TFM-distillation evidence was retrieved this session (gap).

### Inferences
- The conditions for a student to beat its teacher are a student with *more effective capacity or data* than the teacher, noise, and fresh unlabeled data. Here the teacher (TabPFN-3.5) is far stronger than any T4-trainable student, so these conditions do not hold. Ensembling the student with the teacher is the realistic way for distillation to help; this is an untested inference.
- The CutMix synthetic-query recipe is directly applicable as a source of extra "unlabeled" queries when the real unlabeled pool is small. With 1% labels the teacher's context is tiny, so in this thesis the teacher's context quality, not the student, is the bottleneck.
- Regression benefits least from distillation (1.4–3.5% RMSE), so expect the smallest gains on Superconductivity.

### Gaps
- No found paper evaluates TFM distillation at 1–30% labels with a large unlabeled pool, which is exactly the thesis setting.
- The TabPFN-2.5 and TabPFN-3 distillation retention numbers were not retrieved.
- "Distill then self-train" as a named tabular method was not found.

---

## Q4. Ordinal-specific and regression-specific SSL objectives

### Takeaway
For ordinal targets, the standard toolkit is a rank-consistent loss (CORAL or CORN) or soft ordinal labels (SORD). Nothing found shows these combined with semi-supervised pseudo-labels on tabular data, so that combination is open. For regression, RankUp, CLSS, UCVME and heteroscedastic pseudo-labeling are the 2023–2025 field. Their relative ranking flips across papers.

### Cited Findings
- **CORAL** (rank-consistent ordinal regression via K−1 shared-weight binary tasks) and **CORN** (conditional training sets that give rank consistency without a weight-sharing constraint). [prior knowledge, not re-fetched] — [CORAL](https://arxiv.org/abs/1901.07884), [CORN](https://arxiv.org/abs/2111.08851)
- **SORD:** Soft ordinal labels (softmax over the negative distance to the true rank) trained with KL loss. It is simple and works with any classifier. [prior knowledge, not re-fetched] — [SORD, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Diaz_Soft_Labels_for_Ordinal_Regression_CVPR_2019_paper.html)
- **RankUp (NeurIPS 2024):** Adds an auxiliary ranking classifier (pairwise order) alongside regression, plus Regression Distribution Alignment. Code: pm25/semi-supervised-regression. [search-snippet] — [arXiv 2410.22124](https://arxiv.org/abs/2410.22124)
- **UCVME (AAAI 2023):** Uncertainty consistency plus variational model ensembling with Bayesian NNs. **CLSS (NeurIPS 2023):** Recovers ordinal relations among unlabeled samples (spectral seriation) and uses them for contrastive learning. Code: xmed-lab/CLSS. [search-snippet] — [GCLSS paper describing both](https://arxiv.org/abs/2512.09267)
- **GCLSS (arXiv 2512.09267):** Generalized ordinal rankings from spectral seriation for contrastive semi-supervised regression. In its table RankUp has the best MAE of the three baselines (0.460), ahead of CLSS (0.465) and UCVME (0.489); the dataset is not visible in the snippet. **Contradicted** by DKD (arXiv 2508.14082), where RankUp is the least competitive on BVCC. [search-snippet] — [GCLSS](https://arxiv.org/abs/2512.09267); [DKD](https://arxiv.org/abs/2508.14082)
- **Semi-Supervised Regression with Heteroscedastic Pseudo-Labels (NeurIPS 2025):** Weights pseudo-labels by predicted per-sample variance. Its slides list UCVME ahead of CLSS in MAE. [search-snippet] — [arXiv 2510.15266](https://arxiv.org/abs/2510.15266), [NeurIPS 2025 slides](https://neurips.cc/media/neurips-2025/Slides/118197.pdf)

### Inferences
- **Ordinal (NHANES, QWK):** TabPFN-3.5's class posterior can be turned into **SORD-style soft ordinal pseudo-labels**, or decoded by expected rank plus QWK-optimal thresholds. That is cheaper and more principled than hard pseudo-labels. A CORN head on a student trained on these soft targets keeps rank consistency.
- **Regression (Superconductivity):** Heteroscedastic weighting is the regression analogue of SoftMatch. Its variance could come from TabPFN's predictive distribution (TabPFN outputs a bar distribution for regression). This is the closest existing objective to the user's frozen-TabPFN setup, but it has not been tested with a TFM teacher.

### Gaps
- No tabular-specific evidence was found for CORN/CORAL/SORD under SSL. All ordinal SSL evidence is image-based (age, medical grading).
- The datasets and label fractions behind the conflicting RankUp, UCVME and CLSS rankings were not checked in the originals.

---

## Q5. Evidence-based recommendation: what has the best chance of beating frozen TabPFN-3.5?

### Takeaway
No method in the literature has been shown to beat a TabPFN-v2+-class model on few-label tabular data by training a separate student with an SSL objective or with self-supervised pretraining. Pretraining gains are measured against MLPs or random forests, and distillation students trail their TFM teachers by about 1.7–2.8% error. The plausible ways to add value are:
- (a) improve the teacher's *inputs or outputs* with unlabeled data (covered in the earlier report);
- (b) ensemble TabPFN with a distilled or SSL student trained on teacher soft labels plus CutMix queries;
- (c) task-specific output objectives (soft ordinal labels, heteroscedastic regression weighting).

### Cited Findings
- Distilled students recover only about 68–71% of the teacher-vs-student gap and stay below TabPFN-3 in Elo. [fetched] — [Jeong et al. 2026](https://arxiv.org/html/2610.01435v1)
- Students beat teachers only on some low-dimensional datasets (≤21 features in Tanna et al.). Pen Digits (16 features) and NHANES (low-dimensional, depending on preprocessing) fall in this range; Superconductivity (81 features) does not. [fetched] — [arXiv 2605.18654](https://arxiv.org/html/2605.18654v1)
- Tabular self-supervised pretraining at 1–20% labels shows no significant gain over scratch training or RF. [fetched] — [arXiv 2608.24381](https://arxiv.org/abs/2608.24381)
- Target-aware pretraining beats label-free objectives. [search-snippet] — [Rubachev et al.](https://arxiv.org/abs/2207.03208)

### Inferences (recommendations, ranked by expected value; none has direct evidence of beating TabPFN-3.5)

| Task | Best bet | Backbone | Why |
|---|---|---|---|
| Classification (Pen Digits, macro-F1) | TabPFN-3.5 soft labels on labeled + unlabeled + CutMix synthetic rows → TabM or XGBoost student (Jeong recipe), then **average student and TabPFN probabilities** | TabM (or XGBoost) | Low-dimensional, the regime where students sometimes match or beat the teacher; ensembling hedges the 2% average gap |
| Ordinal (NHANES, QWK) | Same distillation, but the targets are **SORD-style soft ordinal pseudo-labels** from the TabPFN posterior, with a CORN/CORAL head; decode by expected rank + tuned QWK thresholds | MLP/TabM with CORN head | QWK rewards ordinal smoothness, and soft ordinal targets and threshold tuning act on exactly that; no tabular SSL evidence, so a real research contribution |
| Regression (Superconductivity, MSE) | Heteroscedastic pseudo-label weighting using TabPFN's predictive variance + RankUp auxiliary ranking loss on the student; or skip students and only tune the TabPFN context | TabM | Distillation gains are smallest for regression (1.4–3.5% RMSE), and with 81 features the student is unlikely to beat the teacher |

- Optional cheap pretraining for the student: **binning-pretext** or **target-aware masked pretraining with TabPFN pseudo-labels** on the 6–15k rows, which takes minutes on a T4. Expect it to help the student, not to beat TabPFN on its own.
- Deprioritize: more threshold variants (FlexMatch, FreeMatch, SoftMatch for classification), Mean Teacher, EMA, MPL, and standalone VIME, SCARF or SubTab. The evidence plus the user's own results say these will not close the TFM gap.
- Check whether full-context or OOF teacher targets work better at 1% labels. The two 2026 papers disagree, and with very few labels a full-context teacher may just echo the labels.

### Gaps
- No direct experiment in the literature tests any SSL objective *on top of* a frozen TabPFN-3.x at 1–30% labels. The recommendations above are extrapolations.
- TabPFN-3.5 itself: no paper or report for "TabPFN-3.5" was retrieved this session. Only the TabPFN-2.5 and TabPFN-3 reports were found.
