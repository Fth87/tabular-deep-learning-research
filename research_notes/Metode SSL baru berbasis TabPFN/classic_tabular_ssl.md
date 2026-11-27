# Classic and deep semi-supervised learning for tabular data: what works (2022–2026), and what carries over to TabPFN

Scope: few-label tabular SSL, with TabPFN-3.5 as the base learner. Thesis tasks: NHANES ordinal (QWK), Pen Digits (macro-F1), Superconductivity regression (MSE), each at 1%, 10% and 30% labels.
Researched 2026-11-27. "UNVERIFIED" marks claims I could not confirm from a fetched primary page.

## Q1. Recent benchmarks: who wins, how often SSL beats supervised GBDT or TabPFN, and in which label regimes

### Takeaway
The only benchmark I found with TabPFN/TabICL baselines shows that frozen tabular foundation models (TFMs) hold the top four ranks. Self-training on top of a TFM adds only about +0.001 to +0.002 balanced accuracy, and graph SSL (Label Propagation/Spreading) and deep SSL (VIME, SCARF, SSLAE) trail CatBoost. Classic self-training on GBDTs helps a little, with typical gains of 0.4 to 3 points. Gains are larger with fewer labels, and some learners lose.

### Cited Findings
- **TFM + SSL benchmark (dansuissa/tabular-foundation-ssl, GitHub, self-reported, not peer reviewed):**
  - **Setup:** 25 methods × 10 OpenML classification datasets × label budgets of 50/100/250/500 × 3 seeds, 3,000 runs in total. Datasets: phoneme, spambase, MagicTelescope, adult, bank-marketing, electricity, satimage, segment, steel-plates-fault and jannis. The protocol is inductive and the metric is balanced accuracy (BA). — [repo](https://github.com/dansuissa/tabular-foundation-ssl)
  - **Mean BA and mean cell rank:**

    | Method | Mean BA | Mean rank |
    |---|---|---|
    | TabICL v2 + self-training | 0.745 | 4.06 |
    | TabICL v2, frozen | 0.743 | 4.14 |
    | TabPFN-3 + self-training | 0.741 | 4.69 |
    | TabPFN-3, frozen | 0.739 | 5.19 |
    | CatBoost | 0.722 | 8.66 |
    | Self-training XGBoost | 0.716 | — |
    | XGBoost | 0.712 | — |
    | SSLAE | 0.690 | — |
    | SCARF | 0.687 | — |
    | VIME | 0.686 | — |
    | Label Spreading | 0.676 | — |
    | Unlabeled retrieval attention | 0.668 | — |
    | Laplacian SSL | 0.617 | — |
    | Label Propagation | 0.600 | — |
    | MLP | 0.563 | — |

    — [repo](https://github.com/dansuissa/tabular-foundation-ssl)
  - Validation-guarded self-training adds +0.0014 BA on TabICL v2 and +0.0023 on TabPFN-3, and "usually falls back to the frozen prediction". A TFM variant wins 31 of 40 dataset × budget cells. — [repo](https://github.com/dansuissa/tabular-foundation-ssl)
  - Classic self-training changes pooled BA as follows: LightGBM +0.012, LR +0.006, XGBoost +0.004, CatBoost −0.008. I derived these from the README table. — [repo](https://github.com/dansuissa/tabular-foundation-ssl)
  - Combining retrieval, Laplacian, pseudo-label and alignment losses did not beat retrieval attention alone. — [repo](https://github.com/dansuissa/tabular-foundation-ssl)
  - The same work is described in a LinkedIn post as joint work with Ofir Lindenbaum's group. Secondary source. — [LinkedIn](https://www.linkedin.com/in/dan-suissa-844590235/)
- **lbr1014/tabular-ssl-benchmark** says it benchmarks classical and modern SSL with a focus on TabPFN. The landing page shows no results. — [repo](https://github.com/lbr1014/tabular-ssl-benchmark)
- **Regularized and curriculum pseudo-labeling** (Kim, Kim and Song, arXiv 2302.14013, preprint):
  - **Setup:** 15 datasets, mostly about 30% labeled.
  - **Average rank, XGBoost on 12 datasets:** no SSL 4.8, fixed-threshold PL 3.3, curriculum PL 3.3, regularized FPL 2.0, regularized CPL (R-CPL) 1.6.
  - **Gains are small:** Madeline +0.033 acc, Albert +0.032, 6-month mortality F1 +0.015, Steel F1 +0.012, Jasmine +0.007, Dilbert +0.006, MNIST +0.001. On Christine, R-CPL gave no gain.
  - **Caveats:** one seed, 3-fold CV, and no significance tests.

  — [arXiv HTML](https://arxiv.org/html/2302.14013v3)
- **SeBA** (Jurek et al., arXiv 2605.08519, SIAM SDM-style proceedings 2026). On tabular semi-supervised few-shot tasks (1/5/10 shots per class), the TabPFN baseline is often weaker than kNN at 1-shot. For example, on OPT (optical digits, close to Pen Digits) the 1-shot accuracies were:

  | Method | 1-shot acc on OPT |
  |---|---|
  | TabPFN | 55.74 |
  | CatBoost | 58.30 |
  | kNN | 65.60 |
  | VIME | 69.26 |
  | STUNT | 76.94 |
  | SeBA | 78.94 |

  At 10-shot on OPT: TabPFN 86.23, CatBoost 85.54, STUNT 89.91. On PIX at 1-shot, TabPFN scored 23.79 against 83.06 for SeBA. SeBA is best in 17 of 24 instances. The TabPFN version is not stated in the text I extracted, so it is likely v1/v2 (UNVERIFIED). — [arXiv](https://arxiv.org/abs/2605.08519)
- **Pretraining** can make tabular DL beat GBDT in some cases, and target-aware pretraining objectives help. The abstract gives no effect sizes. — [Rubachev et al. 2022, arXiv 2207.03208](https://arxiv.org/abs/2207.03208)
- **Survey of self-supervised tabular learning** (Wang et al., arXiv 2402.01204): it benchmarks self-supervised methods on TabZilla and argues they are most useful when labels are scarce. I did not extract its numbers. — [arXiv](https://arxiv.org/html/2402.01204v4)

### Inferences
- With a strong prior-fitted base learner, the room left for SSL is small. At 50 to 500 labels, expect at most about 0.1 to 0.5 BA points from naive pseudo-labeling on TabPFN.
- The exception is the extreme few-shot regime of 1 to 10 labels per class on manifold-structured data such as digits. There, methods that exploit unlabeled geometry (STUNT, SeBA, VIME, kNN, and in the user's runs Label Spreading) can beat TabPFN by large margins. This matches the user's Pen Digits 1% result: about 60 labels, or about 6 per class.
- Deep SSL (VIME/SCARF/SubTab/SSLAE) consistently trails GBDT/TFM once there are more than about 50 labels. This agrees with the user's finding that VIME, SSLAE, GFTab and STUNT lost to RankUp.

### Gaps
- No found benchmark covers ordinal targets (QWK) or regression SSL with TFM baselines. The dansuissa benchmark is classification only, and its per-budget breakdown is only in its CSVs, which I did not fetch.
- GFTab (arXiv 2412.12864) lists TabPFN as a baseline, but I did not extract its numbers.
- I found no 2024–2026 peer-reviewed tabular SSL benchmark at the scale of TabZilla or TALENT. The dansuissa benchmark is a GitHub report.

## Q2. Method families: graph/transductive, self-training variants, co-training, consistency, contrastive, generative

### Takeaway
The pseudo-label methods that reliably help on tabular data share a few features. They are density- or cluster-aware or curriculum-based, they select or reweight samples (DIPS, R-CPL, CAST), and they wrap a GBDT or TFM. Consistency and contrastive deep SSL rarely beat a GBDT outside the few-shot regime. Graph methods win only when the kNN graph matches the label structure.

### Cited Findings
- **Self-training variants**
  - **Regularized pseudo-labeling (R-FPL/R-CPL)** scales each pseudo-label's confidence by its likelihood under the empirical distribution, which favors high-density regions in line with the cluster assumption. It ranks best in 2302.14013, and self-training helped "in all but one case", even after pretraining. — [arXiv 2302.14013](https://arxiv.org/html/2302.14013v3)
  - **CAST (cluster-aware self-training)**, by the same group (arXiv 2310.06380, preprint), regularizes classifier confidence using the local density of each class in the labeled data. Low-density pseudo-labels get lower confidence. The authors claim it adds negligible cost and wins on up to 21 datasets. I found no numbers on the abstract page (UNVERIFIED magnitude). — [arXiv](https://arxiv.org/abs/2310.06380)
  - **DIPS** (Seedat et al., DMLR) is a plug-in selector for any pseudo-labeler (Greedy PL, UPS, FlexMatch, SLA, CSA).
    - **How it selects:** it tracks each labeled and pseudo-labeled sample across training checkpoints. A sample is kept if its mean confidence is at least τ_conf and its mean aleatoric uncertainty p(1−p) is below τ_al; otherwise it is dropped.
    - **Tabular evidence:** 12 datasets at 10% labeled and 50 seeds. DIPS improves nearly every pseudo-labeler and cuts between-method variance from 0.46 to 0.14. It reaches vanilla performance with roughly 60–70% less labeled data.
    - **Synthetic evidence:** 100 labeled, 900 unlabeled, about 30% label noise. Vanilla PL barely beats supervised, while DIPS gives about +20%.

    — [arXiv 2406.13733](https://arxiv.org/html/2406.13733)
  - Plain self-training on GBDTs gives LightGBM +1.2, LR +0.6 and XGBoost +0.4 BA points, and CatBoost −0.8. — [dansuissa repo](https://github.com/dansuissa/tabular-foundation-ssl)
- **Graph and transductive methods**
  - Label Spreading had mean BA 0.676 and Label Propagation 0.600, against 0.722 for CatBoost and 0.739 for frozen TabPFN-3. Coverage was incomplete (105/120 and 111/120 runs). — [dansuissa repo](https://github.com/dansuissa/tabular-foundation-ssl)
  - Laplacian regularization scored 0.617. Retrieval attention over unlabeled rows, a learned-embedding transductive mechanism, was the best trainable SSL at 0.668. — [dansuissa repo](https://github.com/dansuissa/tabular-foundation-ssl)
  - **GFTab (arXiv 2412.12864)** builds geodesic-flow-kernel graphs for mixed-variable tabular SSL and compares against TabPFN, GRANDE, SCARF and VIME. I did not extract results. — [arXiv](https://arxiv.org/html/2412.12864)
- **Consistency, contrastive and self-supervised pretraining**
  - SeBA argues that tabular augmentations such as zero masking, Gaussian noise and marginal resampling "can distort semantics or even generate out-of-distribution samples". It replaces augmentations with two complementary random feature subsets, aligning one view's representations to the kNN graph of the other view. — [arXiv 2605.08519](https://arxiv.org/abs/2605.08519)
  - In SeBA's 1-shot table, VIME and SubTab beat CatBoost and TabPFN on most datasets. Pseudo-Label and Mean Teacher are only marginally better than CatBoost. — [arXiv 2605.08519](https://arxiv.org/abs/2605.08519)
  - STUNT (meta-learning on self-generated tasks from k-means pseudo-labels of random feature subsets) is the strongest prior SS-FSL method in SeBA's tables. — [arXiv 2605.08519](https://arxiv.org/abs/2605.08519)
  - Pretraining was unreliable on skewed data: Saint pretraining on Bank Marketing with 500 labels gave 0.150 F1, against 0.507 without pretraining. — [arXiv 2302.14013](https://arxiv.org/html/2302.14013v3)

### Inferences
- The density-aware confidence of R-CPL/CAST and the learning-dynamics filter of DIPS can be added cheaply to TabPFN pseudo-labeling. TabPFN gives calibrated probabilities, and DIPS-style statistics can be gathered across context subsamples instead of training checkpoints.
- SeBA/STUNT-style random feature-subset views are the tabular analogue of multi-view or co-training. They are also one of the few things that beat TabPFN in very-low-shot settings.

### Gaps
- I found no 2022–2026 tabular evidence for co-training or tri-training, TabMixMatch, Self-Ensembling or generative SSL such as VAE/diffusion SSL. The diffusion-based D2R2 appears in SeBA's tables but runs transductively. These families are unquantified here.
- I did not obtain CAST's numbers or the exact DIPS thresholds.

## Q3. Mechanisms that transfer to in-context learners (frozen model; the context set is the "training")

### Takeaway
There is direct evidence that iterative soft-pseudo-label context augmentation works for TabPFN. LoopTabFM gives +6.35% relative accuracy at 10 labeled + 10 unlabeled. The same idea gives little at 50 to 500 labels (dansuissa). The mechanisms that transfer are context selection and filtering, soft labels, iteration with a validation or risk guard, and debiasing.

### Cited Findings
- **LoopTabFM** (Li et al., arXiv 2506.15329v2, Jan 2026).
  - **Method:** start with TabPFN-v2 on labeled data only. Predict soft labels for the unlabeled rows, then rebuild the context from the true-labeled plus soft-labeled rows and rerun, up to 5 loops. Keep the loop with the lowest risk, where risk penalizes soft labels far from ±1.
  - **Setup:** 17 binary OpenML datasets, 10 labeled + 10 unlabeled examples, 100 splits.
  - **Mean accuracy by loop:**

    | Loop | Mean acc (%) |
    |---|---|
    | 0 | 68.84 |
    | 1 | 70.76 |
    | 2 | 72.35 |
    | 3 | 72.96 |
    | 4 | 73.24 |
    | 5 | 73.21 |

    Most of the gain comes in the first two loops.
  - **Per dataset:** the largest gains are +19.4% on OpenML 1464 and +16.9% on 40701. There are small drops, for example about −1.7% on OpenML 31. The authors attribute these to noise, imbalance and TabPFN's sensitivity to context length.

  — [arXiv 2506.15329](https://arxiv.org/html/2506.15329)
- **Theory from the same paper**
  - One-layer linear attention cannot use unlabeled data: its optimum equals the supervised plug-in estimator.
  - Multi-layer or looped attention can implement polynomial estimators Σ aᵢ(XᵀX)ⁱXᵀy, an EM-like iterative pseudo-labeling. The authors frame looping as the mechanism that unlocks unlabeled data.

  — [arXiv 2506.15329](https://arxiv.org/html/2506.15329)
- **Validation-guarded self-training of TabPFN-3 and TabICL v2** at 50 to 500 labels gives only about +0.002 BA, because the guard usually rejects the pseudo-labeled context. — [dansuissa repo](https://github.com/dansuissa/tabular-foundation-ssl)
- **TabPFN for semi-supervised estimation** (Zhang et al., arXiv 2505.20003):
  - Imputing labels for labeled and unlabeled rows with TabPFN's posterior mean/mode and then running ERM (TabPFN-I) usually beats labeled-only estimation and the specialized SLZ estimator.
  - Mean (fractional, i.e. soft) imputation beats mode (hard) imputation for logistic targets. On OpenML 40983, vanilla scored 5.56 against 1.23 for mean-imputed TabPFN-I.
  - A heuristic prediction-powered-inference debiasing (TabPFN-D) helps on some datasets and hurts on others; for example on ID 225, TabPFN-I scored 1.57 against 3.03 for TabPFN-D.

  — [arXiv 2505.20003](https://arxiv.org/html/2505.20003)
- **DIPS** shows that selecting which labeled samples to train on, not only which pseudo-labels, matters when labels are noisy. — [arXiv 2406.13733](https://arxiv.org/html/2406.13733)

### Inferences
- **Soft labels over hard labels.** The evidence is soft pseudo-labels in LoopTabFM and soft imputation beating hard in 2505.20003. For ordinal NHANES, this suggests expected-value or cumulative soft targets. For regression, the TabPFN posterior mean is already soft.
- **One to two loops capture most of the gain.** Beyond that, risk-guided early stopping is needed.
- **The gain shrinks as labels grow.** It is large at about 10 labels and almost nothing at 50 to 500 labels on binary tasks. Expect the most from the 1% condition (NHANES about 36 labels, Pen Digits about 60, Superconductivity about 150). Expect little at 30%.
- Candidate TFM-compatible mechanisms, inferred and not tested in the sources:
  - DIPS-style keep/drop filtering, using agreement across context subsamples or ensembles instead of training checkpoints.
  - R-CPL/CAST-style density weighting by replicating or subsampling context rows, since TabPFN has no sample weights.
  - Curriculum: add the most confident pseudo-labels first.
  - Multi-view agreement between TabPFN runs on random feature subsets, as in SeBA/STUNT views.

### Gaps
- I found no published TFM-SSL result for regression or ordinal targets, and none for TabPFN-3/3.5 beyond the dansuissa README.
- Whether looping helps multiclass problems with 10 classes, such as Pen Digits, is untested in LoopTabFM, which used binary tasks only.

## Q4. When unlabeled data cannot help, and diagnostics

### Takeaway
Unlabeled data helps only when the marginal p(x) carries information about p(y|x), through clusters or a manifold. Even then, it helps only in sample regimes where unlabeled data reveals structure that labeled data alone cannot. Violated assumptions can make SSL worse than supervised. Practical guards are a validation fallback to the supervised model, density- and confidence-based filtering, and checking whether kNN labels on the graph agree with the true labels.

### Cited Findings
- Singh, Nowak and Zhu (NIPS 2008) find that unlabeled data helps only in certain sample-size regimes, where it is plentiful enough to resolve decision sets that labeled data cannot. In other regimes it does not help. — [paper](https://pages.cs.wisc.edu/~jerryzhu/pub/Uhelp.pdf)
- Lu's thesis argues that without a link between labels and the unlabeled distribution, SSL offers no significant advantage. Under the cluster assumption, SSL "can perform much worse" than ignoring unlabeled data. — [UWSpace](https://uwspace.uwaterloo.ca/handle/10012/4387)
- Oliver et al. (2018) find that unlabeled data drawn from a mismatched distribution can hurt, and that it may be better to pay for labels. This is image data and pre-2022. — [arXiv 1804.09170](https://arxiv.org/pdf/1804.09170)
- The one-layer linear-attention result: with an isotropic task prior, the sample covariance carries no task signal, so unlabeled x alone cannot help a shallow ICL estimator. — [arXiv 2506.15329](https://arxiv.org/html/2506.15329)
- Regularized PL failed to help on Christine, which the authors attribute to the empirical likelihood not capturing feature characteristics. — [arXiv 2302.14013](https://arxiv.org/html/2302.14013v3)
- Self-training is vulnerable to noisy pseudo-labels from erroneous confidence. — [CAST arXiv 2310.06380](https://arxiv.org/abs/2310.06380)
- DIPS shows that label noise in the labeled set can wipe out the benefit of PL, and that filtering restores it. — [arXiv 2406.13733](https://arxiv.org/html/2406.13733)
- In practice, a validation-guarded TFM self-trainer usually falls back to the frozen model, an empirical sign that unlabeled data rarely helps at 50 to 500 labels. — [dansuissa repo](https://github.com/dansuissa/tabular-foundation-ssl)

### Inferences
These diagnostics are inferred from the sources above and should be tested on the thesis data:
1. **kNN-graph label homophily.** On the labeled set, measure how often a point's kNN neighbours share its label (or, for regression, how much the target varies among neighbours). This can use raw features or TabPFN embeddings. High homophily predicts that Label Spreading and pseudo-labeling help, as on digit-like Pen Digits.
2. **Cluster/label alignment.** Compute the ARI or NMI between k-means clusters on unlabeled X and the labels on the labeled subset.
3. **Pseudo-label stability.** Measure agreement across TabPFN context subsamples or seeds. Low agreement or high aleatoric uncertainty suggests filtering or skipping SSL.
4. **Guarded acceptance.** Accept SSL only if cross-validated QWK/F1/MSE improves over frozen TabPFN by more than the seed noise. This is the dansuissa fallback rule.
5. **Label-count regime.** Expect benefit mainly at 1%. At 30%, TabPFN's labeled context already pins down p(y|x).

### Gaps
- I found no tabular-specific "safe SSL" method from 2022–2026 with verified results. Mey and Loog's survey mentions the safe-SSL line, but I did not fetch it.
- I found no published diagnostic validated on tabular benchmarks that predicts SSL gain. The diagnostics above are my proposals, not cited results.
- I found no evidence specific to regression (Superconductivity) on when unlabeled data helps with a TFM.
