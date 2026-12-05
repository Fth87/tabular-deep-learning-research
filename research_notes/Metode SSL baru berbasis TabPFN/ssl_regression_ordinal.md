# Semi-supervised learning for regression and ordinal regression: pseudo-label quality and uncertainty

Context: TabPFN-3.5 context-feedback loop with three variants: (a) median for all rows, (b) median for the most confident half (narrowest q90−q10), (c) a random draw from the predictive distribution. Tasks: NHANES ordinal (QWK, thresholds tuned on validation), Superconductivity regression (MSE).

Marking convention: **[unverified]** means the item comes from background knowledge or a search snippet only, and the page was not opened this session. All other claims were read from the cited page (abstract or HTML full text).

## Q1. Deep SSR methods and their key mechanisms (RankUp, SSR-RCUS, UCVME, CLSS, TNNR, Mean-Teacher/COREG, ordinal SSL, 2024–2026)

### Takeaway
Recent deep SSR work avoids raw point pseudo-targets in one of two ways. Some methods turn regression into a ranking or classification problem, where confidence thresholds work again (RankUp, SSR-RCUS, CLSS/GCLSS). The others keep point pseudo-targets but weight them by a learned or estimated uncertainty (UCVME, SimRegMatch, heteroscedastic pseudo-labels, NeurIPS 2025). Only RankUp's RDA reshapes the *distribution* of pseudo-targets, and it is the closest published analogue to a fix for shrinkage.

### Cited Findings
- **RankUp (Huang, Fu, Tsao; NeurIPS 2024).**
  - **Mechanism:** An Auxiliary Ranking Classifier (ARC) head shares the backbone with the regressor and predicts, for each pair (xi, xj), whether yi > yj. This turns pairs into a 2-class problem, so FixMatch can be applied to unlabeled pairs with a confidence threshold τ = 0.95. Low-confidence pairs contribute no loss. Reported weights: ARC loss 0.2, unlabeled ARC loss 1.0 — [arXiv HTML](https://arxiv.org/html/2410.22124v1); [NeurIPS poster](https://neurips.cc/virtual/2024/poster/94365)
  - **Regression Distribution Alignment (RDA):** Sort the labeled targets and interpolate them to as many values as there are unlabeled points. Sort the regression pseudo-labels, then replace each pseudo-label with the labeled value at the same rank position. This is a quantile remap that keeps the pseudo-label ordering but imposes the labeled marginal. The remapped values become MSE/MAE targets with a warm-up. RDA assumes that (i) labeled and unlabeled targets share a distribution and (ii) the pseudo-label ranking is roughly correct — [arXiv HTML](https://arxiv.org/html/2410.22124v1)
  - **Results (UTKFace, 50 labels, MAE):** supervised 14.13, RankUp 9.96, RankUp+RDA 9.33. With 2,000 labels the gains shrink: 6.28 → 5.61 → 5.51 — [arXiv HTML](https://arxiv.org/html/2410.22124v1)
  - **Failure cases:** RDA without ARC can *hurt*. At 50 labels, RDA alone gives MAE 14.34, worse than supervised (14.13), which the authors attribute to bad rankings. On Yelp (only 5 distinct label values, which resembles an ordinal target), RDA lowered SRCC because many pseudo-labels get mapped to the same value. The paper does **not** frame RDA as a fix for regression-to-the-mean — [arXiv HTML](https://arxiv.org/html/2410.22124v1)
- **SSR-RCUS (Li et al., AAAI 2026).** "Semi-Supervised Regression by Preserving Ranking Relationships Between Close Unlabeled Samples". The title and venue come from the [AAAI OJS listing](https://ojs.aaai.org/index.php/AAAI/article/view/39487) and the official code is at [GitHub changchunli/SSR-RCUS](https://github.com/changchunli/SSR-RCUS). OJS blocked automated fetches, so the mechanism below is from search snippets **[unverified in full text]**.
  - **Mechanism:** It builds mixup samples that lie *close* to each other, assigns them high-confidence pseudo-ranks under a monotonicity assumption (a mixed sample ranks between its sources), and uses them in an auxiliary ranking task that extends RankUp. The authors report the largest gains when labels are scarce.
  - The project's own adaptation of the monotonicity assumption is documented in `6-ssr-rcus/README.md` (local file).
- **UCVME (Dai, Li, Cheng; AAAI 2023).**
  - **Mechanism:** Two co-trained Bayesian NNs. Each predicts a mean and a heteroscedastic (aleatoric) variance. An *uncertainty-consistency loss* makes the two models agree on the variance of unlabeled samples. *Variational model ensembling* (MC dropout plus averaging the two models) produces lower-variance pseudo-labels, and the uncertainty is then used to weight the loss — [arXiv 2302.07579](https://arxiv.org/pdf/2302.07579); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/25890); [code](https://github.com/xmed-lab/ucvme)
  - **Criticism:** A NeurIPS 2025 follow-up shows that UCVME still produces high-variance pseudo-labels even for well-represented age groups — [arXiv 2510.15266](https://arxiv.org/html/2510.15266v1)
- **CLSS (Dai et al., NeurIPS 2023).** Contrastive learning for regression with unlabeled data. It recovers ordinal rankings of unlabeled samples from the feature-similarity matrix via *spectral seriation*, and these rankings supervise the unlabeled predictions — [NeurIPS 2023 paper](https://papers.neurips.cc/paper_files/paper/2023/file/b2d4051f03a7038a2771dfbbe5c7b54e-Paper-Conference.pdf)
  - **GCLSS (arXiv 2512.09267, Dec 2025)** generalizes CLSS to use relative distances from both labeled and unlabeled samples — [arXiv 2512.09267](https://arxiv.org/html/2512.09267v1)
- **TNNR (Wetzel, Melko, Tamblyn).** Twin NN regression predicts *label differences* between pairs. Loops of pairwise differences that pass through unlabeled points must sum to zero, so unlabeled data enter as a consistency constraint. The constraint needs labeled anchors in the loop. The authors report that semi-supervised training noticeably improves TNNR — [arXiv 2106.06124](https://ar5iv.labs.arxiv.org/html/2106.06124)
- **Heteroscedastic Pseudo-Labels (Sun, Wang, et al.; NeurIPS 2025).**
  - **Mechanism:** Each pseudo-label gets an input-dependent variance, and the unlabeled loss is a Gaussian NLL (squared error / σ² + log σ²). A small "uncertainty-learner" MLP predicts log σ² from the prediction and the pseudo-label. It is trained by *bi-level optimization*, so its weights are chosen to make the model do well on a held-out labeled batch (gradient alignment) — [arXiv 2510.15266](https://arxiv.org/html/2510.15266v1); [NeurIPS 2025 proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/30a129d6b8e4229d1ed6d90a65ee1a76-Abstract-Conference.html)
  - **Ablation (IMDB-WIKI 5%, MAE):** fixed variance 9.512; learned variance trained *jointly* (no bi-level) 9.914, which is **worse**; bi-level 9.177. When the uncertainty is learned on the same loss it weights, it inflates σ for hard-but-correct samples and suppresses useful signal — [arXiv 2510.15266](https://arxiv.org/html/2510.15266v1)
  - **Gains shrink at 20% labels:** UCVME or SSDKL beat it on UTKFace and STS-B there — [arXiv 2510.15266](https://arxiv.org/html/2510.15266v1)
- **SimRegMatch (Jo, Kahng, Kim; 2024, Elsevier).** Uncertainty-based filtering of pseudo-labels (MC-dropout variance), plus similarity-based *calibration* that propagates labeled information to unlabeled samples through a feature-similarity matrix — [Korea Univ. portal](https://pure.korea.ac.kr/en/publications/deep-semi-supervised-regression-via-pseudo-label-filtering-and-ca/); MC-dropout detail per [arXiv 2510.15266](https://arxiv.org/html/2510.15266v1)
- **Dual-stream knowledge distillation for robust SSR (arXiv 2508.14082, 2025).** Targets pseudo-label noise so that the student uses pseudo-labels more robustly **[snippet only]** — [arXiv 2508.14082](https://arxiv.org/html/2508.14082v2)
- **COREG (Zhou & Li, IJCAI 2005; TKDE 2007).** Two kNN regressors with different distance metrics. Each picks the unlabeled point whose pseudo-label most *reduces MSE on its labeled neighbourhood* and hands it to the other regressor. The final prediction averages both. Confidence is therefore defined by a labeled-error decrease, not by a variance — [IJCAI 2005](https://ijcai.org/proceedings/2005/66); [SSLR R docs](https://search.r-project.org/CRAN/refmans/SSLR/html/COREG.html) (criterion described in secondary sources)
- **Mean Teacher and Temporal Ensembling** are used as SSR baselines by adapting the consistency loss to MSE — [arXiv 2510.15266 related-work list](https://arxiv.org/html/2510.15266v1); original Mean Teacher: [arXiv 1703.01780](https://arxiv.org/abs/1703.01780) **[unverified, not fetched]**
- **Neighborhood-regularized self-training** uses the teacher's continuous output directly as a regression pseudo-label (MSE), and notes that selecting a subset of pseudo-labeled data helps because wrong labels degrade performance — [arXiv 2301.03726](https://arxiv.org/pdf/2301.03726)
- **SSL for ordinal regression:** No 2024–2026 deep method dedicated to ordered-class SSL with pseudo-labels was found. Ordinal structure enters the SSR literature only through ranking (RankUp ARC, CLSS seriation, SSR-RCUS pseudo-ranks) — searches: [GCLSS](https://arxiv.org/html/2512.09267v1), [RankUp](https://arxiv.org/html/2410.22124v1)

### Inferences
- The project's variant (b), the narrowest q90−q10 half, matches the "uncertainty filtering" family (SimRegMatch, UCVME weighting). With TabPFN the interval comes from a well-calibrated-ish Bayesian approximation instead of MC dropout, which is an advantage. However, the NeurIPS 2025 ablation suggests that *which* uncertainty you use matters. A raw predictive width conflates aleatoric noise with the model's error on the pseudo-target. A selection rule tuned against a held-out labeled split (the bi-level idea, done cheaply as a grid over the kept fraction) is the safer analogue.
- For NHANES (5 levels, QWK), the ranking-based methods are the most natural fit, since QWK rewards correct ordering. RDA-style rank remapping is close to what threshold tuning on validation already does. Expect RDA to be redundant with the cutoff tuning, and possibly harmful because of ties, as on Yelp with 5 values.
- TNNR and CLSS rely on learned representations. With a frozen in-context TabPFN, only the pseudo-target *formation* ideas transfer (ranking, uncertainty weighting, distribution alignment), not the loss designs.

### Gaps
- SSR-RCUS full text was not readable (AAAI OJS bot block). Its exact confidence rule for pseudo-ranks and its reported numbers are unverified here.
- No dedicated *ordinal* SSL paper from 2020–2026 was found in the searches. A narrower search ("semi-supervised ordinal classification", "label distribution ordinal pseudo-label") might surface one.
- UCVME and SimRegMatch numbers were not extracted.

## Q2. Uncertainty-aware pseudo-targets: variance/quantile filtering, conformal selection, heteroscedastic weighting, Bayesian/MC

### Takeaway
For regression, the published evidence favours *soft* weighting by a per-sample variance (Gaussian-NLL style) over hard thresholds, but the uncertainty must be validated against held-out labels or it degrades results. Conformal selection of pseudo-labels exists for classification (CCSSL, FDR-controlled conformal labeling). No published conformal *regression* self-training method was found, so using conformal or CQR interval width to select regression pseudo-labels is an open gap.

### Cited Findings
- **Heteroscedastic weighting:** NLL weighting with a meta-learned variance beats fixed-variance MSE pseudo-labeling, but naive joint learning of the variance is worse than no weighting (IMDB-WIKI 9.914 vs 9.512 MAE) — [arXiv 2510.15266](https://arxiv.org/html/2510.15266v1)
- **UCVME:** aleatoric variance from a Bayesian NN, made consistent across two co-trained models, weights the unlabeled loss; MC-dropout ensembling lowers pseudo-label variance — [arXiv 2302.07579](https://arxiv.org/pdf/2302.07579)
- **SimRegMatch:** MC-dropout variance *filters* pseudo-labels, followed by similarity-based calibration — [Korea Univ.](https://pure.korea.ac.kr/en/publications/deep-semi-supervised-regression-via-pseudo-label-filtering-and-ca/); [arXiv 2510.15266](https://arxiv.org/html/2510.15266v1)
- **Conformal credal self-supervised learning (Lienen et al., COPA/PMLR 2023):** combines inductive conformal prediction with credal self-training, so pseudo-labels are *sets* with conformal validity guarantees. Image classification only — [PMLR v204](https://proceedings.mlr.press/v204/lienen23a.html); [arXiv 2205.15239](https://arxiv.org/pdf/2205.15239)
- **Uncertainty-aware pseudo-label selection** uses regularized conformal prediction sets to select pseudo-labels against miscalibrated networks (classification) — [arXiv 2309.15963](https://arxiv.org/abs/2309.15963v1)
- **Conformal labeling with FDR control** uses a calibration set to pick which auto-labels to trust. Tabular classification (KNN/MLP/XGBoost): retraining on selected samples raised KNN accuracy from 64.92% to 69.60% — [arXiv 2510.14581](https://arxiv.org/pdf/2510.14581)
- **Bayes-optimal pseudo-label selection (Rodemann et al., UAI 2023):** chooses pseudo-samples by an analytic approximation of their *posterior predictive* (pseudo-marginal likelihood), making selection less dependent on the initial fit. Applies to any model with an accessible likelihood and Fisher information — [arXiv 2302.08883](https://arxiv.org/html/2302.08883v5); [PMLR supp](https://proceedings.mlr.press/v216/rodemann23a/rodemann23a-supp.pdf)
- **Conformalized quantile regression (CQR; Romano, Patterson, Candès, NeurIPS 2019):** gives finite-sample calibrated intervals from quantile regressors — [arXiv 1905.03222](https://arxiv.org/abs/1905.03222) **[unverified, not fetched; standard reference]**

### Inferences
- TabPFN already outputs quantiles, so CQR-style calibration of q10/q90 on the labeled validation fold is nearly free. It would make "narrowest interval" a calibrated criterion instead of a raw model output. This is a plausible novel contribution, given that no conformal SSR paper was found.
- For QWK, the relevant uncertainty is the *probability mass of the predictive distribution inside the predicted ordinal bin* (between tuned cutoffs), not the interval width. That probability is directly comparable to FixMatch-style confidence, and it reconnects ordinal SSL to classification thresholds.
- In an in-context model, "weighting" is not available as a loss weight. Practical substitutes are selection (variant b), replication (adding a row several times), or multiple draws (see Q3).

### Gaps
- No paper found on conformal prediction specifically for *regression* pseudo-label selection.
- No evidence found on whether TabPFN regressor quantiles are calibrated at 1% labels (about 36 labeled rows on NHANES). This should be measured directly (q10–q90 coverage on validation).

## Q3. Failure modes (shrinkage / regression-to-the-mean, confirmation bias, distribution mismatch) and fixes

### Takeaway
Point (median or mean) pseudo-targets are a *single deterministic imputation*. Statistics has long shown this understates variance and attenuates relationships. The SSL analogue is a pseudo-labeled set whose target distribution is too narrow, fed back as if it were real. Known fixes are (i) drawing from the predictive distribution (stochastic regression imputation, multiple imputation, stochastic EM), (ii) re-imposing the labeled marginal (RankUp's RDA, ReMixMatch-style distribution alignment), and (iii) ranking-based targets, which are invariant to shrinkage.

### Cited Findings
- **Deterministic imputation understates spread:** Regression imputation places imputed values exactly on the fitted line with no residual variance. Stochastic regression imputation adds residual noise back. Mean imputation attenuates correlations involving the imputed variable — [Wikipedia: Imputation (statistics)](https://en.wikipedia.org/wiki/Imputation_(statistics))
- Single-imputation variance underestimation was Rubin's (1987) motivation for multiple imputation — [arXiv 2310.17434](https://arxiv.org/html/2310.17434v2)
  - **Caveat from the same preprint:** deterministic imputation can still give valid regression *coefficients* and standard errors under conditions (with bootstrap or Robins–Wang variance). The damage is mainly to variance and to the marginal distribution, not necessarily to the conditional mean — [arXiv 2310.17434](https://arxiv.org/html/2310.17434v2)
- **Confirmation bias:** fitting wrong pseudo-labels with plain MSE "rigidly fits incorrect pseudo-labels", which compounds over training; naive pseudo-labeling causes error accumulation — [arXiv 2510.15266](https://arxiv.org/html/2510.15266v1)
  - Arazo et al., "Pseudo-Labeling and Confirmation Bias in Deep SSL" (IJCNN 2020) is the classic classification reference — [arXiv 1908.02983](https://arxiv.org/abs/1908.02983) **[unverified, not fetched]**
  - EM-view variational pseudo-labelling learns a threshold as a remedy for confirmation bias — [arXiv 2305.01747](https://arxiv.org/pdf/2305.01747.pdf) **[snippet only]**
- **Distribution alignment for regression:** RankUp's RDA is a rank-preserving quantile remap of pseudo-labels to the labeled target distribution. It assumes labeled and unlabeled data share a distribution, which is a distribution-mismatch risk, and that the ranking is accurate. It hurt with only 5 label values (Yelp) and without the ranking head — [arXiv 2410.22124](https://arxiv.org/html/2410.22124v1)
  - The classification version, ReMixMatch distribution alignment, is at [arXiv 1911.09785](https://arxiv.org/abs/1911.09785) **[unverified, not fetched]**
- **Ranking-based targets:** RankUp ARC, CLSS seriation, and SSR-RCUS pseudo-ranks supervise *order*, which is unaffected by a monotone shrinkage of the scale — [RankUp](https://arxiv.org/html/2410.22124v1); [CLSS](https://papers.neurips.cc/paper_files/paper/2023/file/b2d4051f03a7038a2771dfbbe5c7b54e-Paper-Conference.pdf); [SSR-RCUS OJS](https://ojs.aaai.org/index.php/AAAI/article/view/39487)
- **Unlabeled points in a TabPFN-like prompt:** in a related tabular in-context SSL thread, informal reports (LinkedIn, anecdotal) say plain pseudo-labeling was not a strong fix — [search result](https://fr.linkedin.com/in/dan-suissa-844590235) **[anecdotal, unverified]**

### Inferences
- Variant (a), median for all rows, is exactly single deterministic imputation. Once these rows enter the context, TabPFN sees many points lying on its own regression surface with zero residual. The likely effect is that the posterior believes the noise level is lower and the function is more certain, so predictions shrink further toward the current fit (self-reinforcement). For MSE on Superconductivity this may be mild, since the conditional mean is preserved. For QWK on NHANES it can matter more, because compressed predictions collapse into the middle classes. Tuned cutoffs partly compensate, but only on the validation distribution.
- Variant (c), a random draw, is stochastic regression imputation / one SEM draw. It restores the marginal spread but adds noise per row. Averaging over M draws (several contexts, then averaging the predictions) is the multiple-imputation version and should cut that variance. It is the principled default.
- Variant (b) trades coverage for accuracy. The rows kept are those with narrow intervals, often in dense, central regions of the target, so it *also* biases the pseudo-labeled marginal toward the centre (selection-induced distribution mismatch). A diagnostic is to compare the histogram or quantiles of pseudo-targets against the labeled y.
- A cheap RDA analogue for TabPFN is to quantile-map the pseudo-target medians to the labeled y distribution before adding them to the context. Given the RankUp evidence, test it with and without the ranking assumption (check the Spearman correlation of pseudo-targets vs. truth on validation).

### Gaps
- No paper found that measures pseudo-label *variance shrinkage* in deep SSR directly. RankUp does not frame RDA that way, and the heteroscedastic paper reports only per-group pseudo-label spread vs UCVME.
- ReMixMatch, Arazo et al., and Rubin (1987) were not fetched this session.

## Q4. Theory: self-training ↔ EM, stochastic EM, multiple imputation, Bayesian posterior predictive (PFN/in-context)

### Takeaway
Self-training with hard point targets is a "hard/classification-EM" approximation. Self-training with *sampled* targets is stochastic EM (one draw) or multiple imputation (several draws). For a PFN, which approximates the Bayesian posterior predictive in one forward pass, repeatedly drawing a pseudo-target and adding it to the context is formally *predictive resampling*, the construction behind Fong–Holmes–Walker martingale posteriors. That gives variant (c) a clean Bayesian interpretation that variants (a) and (b) lack.

### Cited Findings
- **Stochastic EM (Celeux & Diebolt, 1985/1986):** replaces the E-step with a single random imputation from the conditional distribution of the missing data, then maximizes the completed-data likelihood. The iterates do not converge to a point but to a stationary distribution whose mean is asymptotically efficient. The random step helps escape the first local maximum, and SAEM anneals the randomness back to EM. Sources disagree on the year (1985 vs 1986) — [Nielsen, Bernoulli 2000](https://projecteuclid.org/euclid.bj/1081616701); [arXiv 1303.5737](https://arxiv.org/pdf/1303.5737) (secondary descriptions)
- **Multiple imputation (Rubin 1987):** motivated by single-imputation variance underestimation — [arXiv 2310.17434](https://arxiv.org/html/2310.17434v2)
- **EM ↔ pseudo-labeling:** pseudo-labelling can be cast as EM, and a variational extension learns the selection threshold — [arXiv 2305.01747](https://arxiv.org/pdf/2305.01747.pdf) **[snippet only]**
- **PFNs approximate Bayesian inference:** a PFN trained on prior samples gives an approximation of the posterior predictive for a real dataset and test point in one forward pass (Müller et al., ICLR 2022) — [arXiv 2112.10510](https://arxiv.org/abs/2112.10510v5)
- **Martingale posteriors / predictive resampling (Fong, Holmes, Walker; JRSS-B 2023):**
  - **Procedure:** repeatedly draw unobserved future observations from the one-step predictive and append them (sequential imputation), then recompute the statistic.
  - **Link to Bayes:** under the standard Bayesian predictive, Doob's theorem makes predictive resampling *identical to posterior sampling*.
  - **Condition:** this requires predictives that are conditionally identically distributed, which "greatly constrains" the admissible class.
  - [arXiv 2103.15671](https://arxiv.org/abs/2103.15671); [JRSS-B](https://academic.oup.com/jrsssb/article/85/5/1357/7597700)
- **Unlabeled data in in-context learning:** multilayer or looped transformers can exploit unlabeled demonstrations by implicitly forming polynomial estimators. The paper draws connections to EM as iterative pseudo-labeling and *loops off-the-shelf tabular foundation models* to improve semi-supervised tabular learning over single-pass inference. Its theory covers binary Gaussian mixtures, i.e. classification (Li, Chang, Kara, Liu, Roy-Chowdhury, Oymak; arXiv 2025, v2 Jan 2026) — [arXiv 2506.15329](https://arxiv.org/abs/2506.15329)
  - A search snippet claimed the paper uses "soft pseudo-labels generated by repeatedly running the tabular foundation model with validation-risk control". The abstract page did not confirm this **[unverified]**.
- **Approximately Bayes-optimal pseudo-label selection** uses the posterior predictive of pseudo-samples as the selection criterion — [arXiv 2302.08883](https://arxiv.org/html/2302.08883v5)

### Inferences
- **Variant (c) as stochastic EM:** "Draw ỹ ~ p_TabPFN(y | x, D_context) and append (x, ỹ)" is one SEM imputation step, with TabPFN's in-context conditioning playing the M-step.
  - **Martingale-posterior reading:** if the draws are appended *sequentially* (each draw conditioned on the previous draws), the procedure is predictive resampling. The resulting predictions at test points are, under the CID condition, samples from a posterior. Averaging across M independent resampled contexts is then a Monte Carlo estimate of the *same* posterior predictive, so in theory it should add no new information about the mean.
  - **Where gains come from:** any gains have to come from the PFN being an *imperfect* Bayesian, or from the unlabeled x-distribution being informative (the cluster/manifold assumption). This is a useful framing of *why* SSL with a near-Bayesian model can only modestly help, and why variant (a) can hurt: a median is not a draw, so it breaks the CID and Bayesian equivalence and overstates certainty.
  - **Caveat:** TabPFN is not exactly CID or exchangeable (the ordering and size of the context matter), so this equivalence is approximate. That is an inference, not a cited result.
- Variant (a) corresponds to hard EM / conditional-mean imputation. It is expected to be the most prone to self-reinforcing shrinkage.
- A principled improvement grounded in Rubin is multiple imputation: M contexts, each with independent draws, then average the predictive distributions (mixture) for test rows. For QWK, threshold the mixture median or optimise cutoffs on the mixed predictions.

### Gaps
- No paper found that analyses self-training *for PFNs/TabPFN regression* specifically, or that tests whether TabPFN's predictive satisfies the CID condition.
- Implementation details of the looped tabular foundation model (arXiv 2506.15329), including whether it uses TabPFN and soft labels, were not confirmed from the full text.
- The original Celeux–Diebolt and Rubin (1987) texts were not fetched; descriptions come from secondary sources.
