# Novelty gaps for a new SSL method on frozen tabular foundation models (TabPFN-style)

Search date: 2026-11-27. About 15 tool calls, so this is a scan, not a full literature review.
How to read the status labels:
- **TFM prior work FOUND**: a TFM paper already does it.
- **No TFM prior work found**: I searched and found none, but that is not proof it does not exist.
- **Not searched**: I did not look.
Classic (non-TFM) references marked "(ID from memory)" have arXiv IDs I recalled but did not re-fetch in this session. Check them before citing.

## Q0. Directly competing 2025–2026 TFM + unlabeled-data work (the landscape)

### Takeaway
At least three TFM lines already use unlabeled rows:
- LoopTabFM: inference-time pseudo-label looping.
- SemiTabICL: a PFN *pretrained* to use unlabeled context rows.
- LUCoS: uses unlabeled rows only to choose which rows to label.

Two independent sources find that pseudo-labeling or self-training on frozen TabPFN-3 / TabICL v2 gives near-zero or inconsistent gains. This matches the thesis finding that TabPFN alone is a very strong baseline.

### Cited Findings
- **LoopTabFM (Li et al., NeurIPS 2025)**
  - Theory: single-layer linear attention cannot use unlabeled examples. Deeper or looped transformers can emulate semi-supervised algorithms.
  - Method: LoopTabFM reruns TabPFN-v2 several times and assigns soft pseudo-labels to unlabeled rows each round. Loop-0 (TabPFN-v2 on labeled data only) is the baseline.
  - Results: reports >10% gain over baseline with only ~10 extra unlabeled samples. Notes TabPFN is sensitive to input length.
  - Sources: [arXiv 2506.15329](https://arxiv.org/html/2506.15329), [NeurIPS PDF](https://papers.nips.cc/paper_files/paper/2025/file/2dea235ca617af4afe4e1ac50d1d19ba-Paper-Conference.pdf)
- **SemiTabICL (Kobialka, Hülskamp, Nagler, Rügamer, 10 Oct 2026)**
  - Argument: common PFN priors are "non-separable", so a PFN's predictions depend on the query features too. This dependence lets PFNs learn from extra unlabeled rows.
  - Method: SemiTabICL is a TabICL-architecture PFN pretrained with unlabeled rows (labels dropped, 30% of each sequence labeled).
  - Results: average accuracy is TabICL 72.6%, SemiTabICL 73.3%, oracle 77.9%. Paired gains are +0.63 (semi-TALENT) and +0.48 (semi-UCI).
  - Control: shuffling columns in the unlabeled context removes the gain (−0.03 / +0.01).
  - Source: [arXiv 2610.14989](https://arxiv.org/abs/2610.14989)
  - Note: this needs *pretraining*. It is not a frozen-model method.
- **LUCoS (Ipas et al., 26 May 2026)**
  - Uses unlabeled rows and unsupervised PFN embeddings to pick representative medoids *to label* as context. This is active / context selection, not SSL.
  - Ranks first on mean AUC/ACC/F1 across 67 OpenML-CC18 datasets and 6 low-label budgets.
  - No pseudo-labels are mentioned in the abstract.
  - Source: [arXiv 2605.27254](https://arxiv.org/abs/2605.27254)
- **Test-Time Compute for TFMs (Ning et al., 8 Oct 2026)**
  - Covers TabPFN-3 and other TFMs on TabArena.
  - Adaptation (DiagScale) and *selective* aggregation give consistent gains.
  - Greedy selection over 96 preprocessing / pool configurations cuts error by 2.4% relative. Uniform averaging *increases* error.
  - Context construction and retrieval / expansion give no consistent gain.
  - A search snippet suggested that pseudo-labeled examples gave no consistent improvement and that a "whole-query pseudo-label" control was strongly negative (about −12.7). This was **not confirmed** from the abstract page.
  - Sources: [arXiv 2610.12005](https://arxiv.org/abs/2610.12005), [PDF](https://arxiv.org/pdf/2610.12005)
- **Independent benchmark repo (dansuissa/tabular-foundation-ssl, not peer-reviewed)**
  - Setup: 25 methods, 10 OpenML datasets, 50–500 labels.
  - Rankings: self-trained TabICL v2 scores 0.745 balanced accuracy, frozen TabICL v2 0.743.
  - Validation-guarded self-training adds only +0.0014 (TabICL v2) and +0.0023 (TabPFN-3), and often falls back to the frozen prediction.
  - Label propagation scores 0.600 and label spreading 0.676.
  - Source: [GitHub](https://github.com/dansuissa/tabular-foundation-ssl)
- **Pseudo-labels with TabPFN as a surrogate for evolutionary optimization**: combining them was less effective. The authors blame uncertainty added by the pseudo-labels. — [arXiv 2609.18130](https://arxiv.org/pdf/2609.18130)
- **"TabPFN: One Model to Rule Them All?"**: out-of-the-box TabPFN sometimes beats specialized methods for semi-supervised *parameter estimation* (a statistical estimand, not prediction). The abstract does not give the mechanism. — [arXiv 2505.20003](https://arxiv.org/abs/2505.20003)
- **Tab-Loop (Vaidhya et al., Oct 2026)**: loops shared *network blocks* at inference. It does not loop over predictions and uses no pseudo-labels, so it is not an SSL method. — [arXiv 2610.14998](https://arxiv.org/abs/2610.14998)

### Inferences
- "Plain pseudo-labeling / self-training on a frozen TFM" is both done and weak.
- A new method has to explain *why* it beats frozen TabPFN when naive self-training does not. The likely answer is a selection or debiasing mechanism.
- The strongest positive evidence (SemiTabICL) needs pretraining, which is outside the compute budget. Its column-shuffle control does show that joint feature structure in unlabeled rows carries the signal.
- The Ning et al. result (selective > uniform aggregation of preprocessing views) is indirect support for view-based selection.

### Gaps
- I could not read the full text of 2610.12005 to confirm its pseudo-label numbers.
- I did not run Semantic Scholar "cited by" for TabPFN v2 (Nature 2025) or LoopTabFM, so there may be more 2026 follow-ups.

## Q1. Multi-view agreement / co-training inside the TFM context

### Takeaway
**No TFM prior work found** that uses TabPFN ensemble members, feature subsets, preprocessing transforms, or context subsets as *views* and gives pseudo-labels only where the views agree. The general idea is old (co-training, tri-training, FixMatch). In LLM in-context learning (ICL), related work uses self-generated labels but not view agreement.

### Cited Findings
- **Co-training basics**: needs views that are conditionally independent, or at least diverse. Obtaining views from tabular data with an undivided attribute set is called an open question. — [Three-Way Co-Training, Mathematics 2023](https://www.mdpi.com/2227-7390/11/15/3348)
- **Diversity can replace independence (Wang & Zhou 2013)**: as cited in a review. — [arXiv 2311.18083](https://arxiv.org/pdf/2311.18083)
- **Meta Co-Training**: bi-level optimization of pseudo-labels across two views, with views apparently built from pretrained models (vision, not tabular). — [arXiv 2311.18083](https://arxiv.org/pdf/2311.18083)
- **LLM ICL with self-generated labels**
  - Gu et al.: self-annotated demonstrations can beat ground-truth ICL. The iterative IterPSD adds up to 6.8% on classification. — [arXiv 2503.03062](https://arxiv.org/html/2503.03062v2)
  - MAPLE: picks impactful unlabeled samples, pseudo-labels them with the LLM, and adaptively picks them per query. It reports that simply using unlabeled samples as demonstrations gives "marginal and unstable" gains. — [arXiv 2505.16225](https://arxiv.org/pdf/2505.16225)
  - Many-shot ICL (Agarwal et al. 2024, includes "unsupervised ICL" with inputs only): [arXiv 2404.11018](https://arxiv.org/abs/2404.11018) (ID from memory)
  - Self-ICL: [arXiv 2305.15035](https://arxiv.org/abs/2305.15035) (ID from memory)
- **Diverse views already exist inside TabPFN**: TabPFN-3 already ensembles over different preprocessings, with diminishing returns. Selective (greedy) aggregation helps and uniform averaging hurts. — [arXiv 2610.12005](https://arxiv.org/abs/2610.12005)
- **FixMatch** (agreement between weak and strong augmentations plus a confidence threshold): [arXiv 2001.07685](https://arxiv.org/abs/2001.07685) (ID from memory)

### Inferences
- The most defensible novel angle is to treat TabPFN's own internal ensemble members (preprocessing × feature-subsample × context-subsample) as co-training views and gate pseudo-labels on cross-view agreement. To me this looks unclaimed for TFMs.
- Risk: TabPFN views are highly correlated because they share weights and data, so agreement may be close to plain confidence. The thesis must show that agreement adds information beyond max-probability.

### Gaps
- Not searched: "disagreement-based uncertainty TabPFN" or ensemble-variance uncertainty papers.
- Not searched: tri-training with TFMs specifically.

## Q2. Leave-one-out / cross-fitted pseudo-labels

### Takeaway
**No TFM prior work found** that cross-fits pseudo-labels so that a row's own pseudo-label never sits in the context used to predict it. LoopTabFM-style looping puts each unlabeled row's own soft label back into the context, which is exactly the confirmation-bias channel cross-fitting would cut. The nearest analogues are in statistics (cross-prediction / PPI) and in TabOmics' out-of-fold embeddings.

### Cited Findings
- **Cross-prediction-powered inference**: uses cross-fitting to impute missing labels instead of a single data split, and gives tighter intervals than split PPI. — [arXiv 2309.16598](https://arxiv.org/pdf/2309.16598)
- **Doubly Robust Self-Training**: a doubly robust mixture of true and pseudo-labels beats a naive mix. — [arXiv 2306.00265](https://arxiv.org/pdf/2306.00265)
- **Self-training estimator bias**: earlier self-training analyses covered only biased estimators, and later work adapts a PPI-style loss. — [arXiv 2510.22586](https://arxiv.org/pdf/2510.22586v1)
- **Debiased Self-Training (DST, Chen et al., NeurIPS 2022)**: separates pseudo-label generation from use, with an adversarial worst-case head. — [arXiv 2202.07136](https://arxiv.org/abs/2202.07136) (ID from user brief and memory)
- **FineSSL**: foundation-model confidence is unreliable, and pretrained backbones add bias in SSL. — [arXiv 2405.11756](https://arxiv.org/pdf/2405.11756)
- **TabOmics (out-of-fold embeddings)**: computes training-row embeddings out of fold (class-stratified folds), because a row's embedding would otherwise depend on its own label. This is the same leakage logic, used for embeddings rather than pseudo-labels. — [arXiv 2611.15329](https://arxiv.org/pdf/2611.15329) (seen in a search snippet only)
- **Cheap leave-one-out in TabPFN**: in-context learning allows exact "retraining" by changing the context, which is what makes Data Shapley/LOO cheap in TabPFN. — [arXiv 2403.10923](https://arxiv.org/abs/2403.10923)

### Inferences
- Cross-fitted pseudo-labels on TabPFN are cheap: K folds of unlabeled rows means K forward passes. They also have a clean motivation (removing self-confirmation in looping) and a link to PPI theory. This is a good novelty candidate, especially paired with Q1.

### Gaps
- I did not check whether LoopTabFM excludes a row's own pseudo-label. From the method description it appears not to, but this needs confirmation from the full paper ([arXiv 2506.15329](https://arxiv.org/html/2506.15329)).

## Q3. Validation-free selection signals (entropy, agreement, PFN likelihood of labeled rows)

### Takeaway
TabPFN has already been used for data valuation (Data Shapley via exact in-context "retraining"). **No TFM prior work found** that scores *pseudo-labels* by how much they improve the in-context likelihood of held-out *labeled* rows. That mechanism is a plausible novel selector.

### Cited Findings
- **Data valuation in TabPFN**: Data Shapley as a Kernel-SHAP variant with exact in-context retraining, used to select a training subset for context. LOO is mentioned as possible. — [arXiv 2403.10923](https://arxiv.org/abs/2403.10923)
- **Context sampling**: at matched budget, prototype/instance selection does not beat uniform random context enough to justify its cost. — [arXiv 2607.26628](https://arxiv.org/pdf/2607.26628) (snippet only; the ID looked odd to the search tool, so verify it)
- **Validation-guarded self-training**: in the independent benchmark it mostly fell back to the frozen model. With tiny label budgets, validation-based gating is weak. — [GitHub](https://github.com/dansuissa/tabular-foundation-ssl)
- **MAPLE**: selects "impactful" unlabeled samples for LLM ICL, which is an analogous selection idea. — [arXiv 2505.16225](https://arxiv.org/pdf/2505.16225)

### Inferences
- A "labeled-row predictive log-likelihood gain" criterion (add a candidate pseudo-labeled batch, then measure the change in held-out labeled NLL across folds) uses *all* labeled rows rather than a split-off validation set. That suits the 1% regime.
- Cost: one forward pass per candidate batch, so it is feasible on a T4 with batched candidates.

### Gaps
- **Not searched**: DIPS (Seedat et al., data-centric pseudo-label selection via training dynamics). I could not verify its arXiv ID in this session.
- **Not searched**: PFN marginal-likelihood / Bayesian model-evidence papers.

## Q4. Weighting pseudo-labeled rows in a model without sample weights

### Takeaway
**No TFM prior work found** on giving pseudo-labeled context rows soft weights through replication or subsampling. The closest TFM work is DistPFN (ICML 2026), which corrects class-prior / majority-class bias at test time by rescaling posteriors. That is distribution alignment on the *output* side.

### Cited Findings
- **DistPFN**
  - Finds that TabPFN is vulnerable to label shift and overfits to the training majority class.
  - Fix: rescales each test instance's predicted class probabilities, with no retraining.
  - DistPFN-T scales the correction strength by temperature.
  - Evaluated on 250+ OpenML datasets with TabPFN-v2, LoCalPFN, and TabICL. Reported close to an oracle that knows the true test prior, and better than EM-based (EME) and BBE baselines.
  - Sources: [arXiv 2605.04363](https://arxiv.org/html/2605.04363v2), [PMLR](https://proceedings.mlr.press/v306/lee26aw.html)
- **Distribution alignment / class balance in pseudo-labels (vision SSL, IDs from memory)**
  - FreeMatch (self-adaptive thresholds and class fairness): [arXiv 2205.07246](https://arxiv.org/abs/2205.07246)
  - DARP (distribution-aligned refinement of pseudo-labels): [arXiv 2007.08844](https://arxiv.org/abs/2007.08844)
  - Debiased pseudo-labels for naturally imbalanced data: [arXiv 2201.01490](https://arxiv.org/pdf/2201.01490)
- **TabPFN context sensitivity**: TabPFN is sensitive to context length and composition, so replication or subsampling would change predictions non-linearly. — [arXiv 2506.15329](https://arxiv.org/html/2506.15329)

### Inferences
- Pseudo-labels from TabPFN will carry its majority-class bias (DistPFN's finding). For NHANES ordinal and the 10-class Pen Digits, class-balanced selection of pseudo-labeled rows is a cheap, well-motivated part of a method. On its own it is not novel.
- Soft labels via replication are weak novelty. I would treat this as an engineering component, not the main contribution.

### Gaps
- Not searched: whether TabPFN/TabICL APIs or forks support per-row weights or soft-label context natively.

## Q5. Label propagation / kNN smoothing on TFM embeddings plus TFM predictions

### Takeaway
In vision, combining foundation-model (CLIP) zero-shot predictions with transductive graph or information-maximization regularization over the unlabeled set is mature (TransCLIP, TIM++, LaplacianShot). **No TFM prior work found** that runs label propagation or a Laplacian/TIM-style transductive refinement on TabPFN/TabICL embeddings anchored to TFM predictions. Plain label propagation on raw tabular features is weak.

### Cited Findings
- **TransCLIP**: a plug-in transductive layer on VLM output embeddings with a KL term toward zero-shot text predictions. It beats vision-only transductive few-shot methods. Applying existing transductive methods directly to VLMs sometimes performs *worse* than inductive zero-shot. — [arXiv 2406.01837](https://arxiv.org/pdf/2406.01837)
- **TIM**: maximizes mutual information between query features and predictions, with cross-entropy on the support set. The label-marginal term is key. — [arXiv 2008.11297](https://arxiv.org/pdf/2008.11297)
- **TIM++ (AAAI 2026)**: adds a KL regularizer toward CLIP zero-shot outputs. Reports +19.25% (1-shot) and +10.88% (2-shot) over TIM across 11 datasets. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/37598)
- **LaplacianShot**: Laplacian smoothing over query features plus nearest-support anchoring. — [arXiv 2006.15486](https://arxiv.org/abs/2006.15486) (ID from memory)
- **Adaptive Anchor Label Propagation**: optimizing labeled anchor positions matters for label propagation. — [arXiv 2310.19996](https://arxiv.org/pdf/2310.19996)
- **TFM attention as neighbor reading**: TFM prediction reads labels from similar training rows via attention, which is one-shot and not iterative. TFMs mask test rows so each attends only to the labeled context, so there is no test-to-test propagation. — [Tab-Loop arXiv 2610.14998](https://arxiv.org/html/2610.14998), [TabFM arXiv 2609.37959](https://arxiv.org/pdf/2609.37959)
- **Label propagation baselines are weak on tabular data**: label propagation scored 0.600 and label spreading 0.676 balanced accuracy, versus 0.743 for frozen TabICL v2. — [GitHub](https://github.com/dansuissa/tabular-foundation-ssl)
- **Unsupervised PFN embeddings give a better geometry than raw features** (shown for context selection). — [LUCoS arXiv 2605.27254](https://arxiv.org/abs/2605.27254)

### Inferences
- A "TransCLIP-for-TabPFN" method (a transductive objective over TFM embeddings of the unlabeled pool, KL-anchored to TabPFN's predictive distribution) is a clear, citable gap. It needs no TabPFN fine-tuning and is cheap: one embedding pass plus a small optimization.
- The column-shuffle control in SemiTabICL (unlabeled joint structure matters) supports building a graph on joint embeddings.
- It is classification-native. Regression (Superconductivity) would need a Gaussian or quantile-binned variant, and TabPFN's binned regression output could make that natural.

### Gaps
- Not searched: Zhu & Ghahramani label propagation primary URL, or LP on CLIP/DINO features (e.g. Iscen et al. CVPR 2019).
- Not searched: PT-MAP.

## Q6. Test-time / transductive adaptation for TFMs

### Takeaway
Label-shift test-time adaptation (TTA) for TFMs exists (DistPFN). Test-time compute studies exist (Ning et al.). Putting test rows into the context *unlabeled* is what SemiTabICL does, but only with a pretrained-for-it model. Standard TFMs mask test-to-test attention. **No TFM work found** that runs Saerens-EM prior adaptation as a method, as opposed to a baseline.

### Cited Findings
- **DistPFN**: test-time posterior adjustment. EM (EME) appears only as a baseline that it beats. — [arXiv 2605.04363](https://arxiv.org/html/2605.04363v2), [ICML poster](https://icml.cc/virtual/2026/poster/65971)
- **AdapTable**: TTA for tabular data (non-TFM), using a shift-aware uncertainty calibrator and a label-distribution handler. — [arXiv 2407.10784](https://arxiv.org/pdf/2407.10784)
- **Test-time compute for TFMs**: adaptation (DiagScale, 0.003–0.03% of parameters) gives consistent gains. — [arXiv 2610.12005](https://arxiv.org/abs/2610.12005)
- **Unlabeled rows in context need a pretrained PFN**: a PFN must be pretrained to use extra unlabeled rows (SemiTabICL); query-feature dependence exists in standard PFNs through non-separable priors. — [arXiv 2610.14989](https://arxiv.org/abs/2610.14989)
- **Prior-shift EM background**: EM-based MLE of priors from posteriors. — [arXiv 2106.11695](https://www.arxiv.org/pdf/2106.11695)
- **Drift-Resilient TabPFN**: handles temporal shift through its pretraining prior, not at test time. — mentioned in [DistPFN-related search results](https://proceedings.mlr.press/v306/lee26aw.html) (not independently fetched)

### Inferences
- The thesis splits are random iid splits, so label-shift TTA probably matters little. Its relevance is mainly to correcting the class-prior bias of pseudo-labels (Q4).
- A light-fine-tuning option close to DiagScale, trained on labeled plus agreement-gated pseudo-labeled rows, is a feasible "light fine-tuning" extension. **No prior TFM-SSL work found.**

### Gaps
- I did not confirm whether TabPFN v2/3 attends test-to-test at all (the TabFM paper says test rows attend only to the labeled context for that model).

## Q7. 2025–2026 papers combining several mechanisms with TabPFN/TabICL

### Takeaway
**None found** that combines multi-view agreement + cross-fitting + likelihood-based selection + transductive embedding refinement for a frozen TFM. The closest combos are:
- LoopTabFM: looping plus soft pseudo-labels.
- SemiTabICL: pretrained unlabeled context.
- Validation-guarded self-training in the dansuissa benchmark.

### Cited Findings
- [LoopTabFM, arXiv 2506.15329](https://arxiv.org/html/2506.15329)
- [SemiTabICL, arXiv 2610.14989](https://arxiv.org/abs/2610.14989)
- [LUCoS, arXiv 2605.27254](https://arxiv.org/abs/2605.27254)
- [Test-time compute for TFMs, arXiv 2610.12005](https://arxiv.org/abs/2610.12005)
- [dansuissa/tabular-foundation-ssl](https://github.com/dansuissa/tabular-foundation-ssl)
- [DistPFN, arXiv 2605.04363](https://arxiv.org/html/2605.04363v2)

### Inferences (novelty ranking for a frozen-TFM SSL thesis)
1. **Cross-fitted, view-agreement pseudo-labels** (Q1 + Q2). No TFM prior work found. It directly fixes LoopTabFM's self-confirmation loop, is cheap (K × V forward passes), and has a theoretical hook (PPI / cross-prediction, DST).
2. **Transductive refinement on TFM embeddings, KL-anchored to TabPFN predictions** ("TransCLIP for TFMs", Q5). No TFM prior work found. The vision analogue gives strong gains, it is training-free, and it is natural for Pen Digits. It needs adaptation for regression and ordinal targets.
3. **Labeled-likelihood-gain pseudo-label selection** (Q3). No TFM-SSL prior work found. TabPFN makes leave-one-out / influence-style scoring cheap (2403.10923). It is a novel selector but probably a secondary contribution.
4. Class-balanced pseudo-label selection and soft weighting (Q4) and label-shift TTA (Q6) are supporting components only. DistPFN and FreeMatch/DARP cover the ideas.
- Main risk to any method: two independent evaluations show frozen TFM plus self-training adds about +0.002. The thesis needs ablations showing the gain comes from the new selection or debiasing, at the 1% label budget, where gains are most plausible.

### Gaps
- No Semantic Scholar "cited by" sweep was done for TabPFN v2 (Nature 2025) or LoopTabFM. This is the most important remaining check before claiming novelty.
- I did not read full texts of 2610.12005, 2610.14989, or 2605.27254 to check their related-work sections for other TFM-SSL papers.
- Ordinal (QWK) and regression SSL with TFMs: **not searched**.
