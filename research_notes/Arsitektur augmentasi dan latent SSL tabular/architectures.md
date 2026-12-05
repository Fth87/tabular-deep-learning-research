# Backbone architectures for few-label tabular SSL (2024–2026)

Scope: which model families should host the thesis' SSL method on NHANES ordinal (QWK), Pen Digits (macro-F1), Superconductivity (MSE) at 1/10/30% labels, on Kaggle T4x2. SSL-with-TFM methods (LoopTabFM, SemiTabICL, CF-MIC, EGPR, DiagScale-SSL) are covered in `reports/Metode SSL baru berbasis TabPFN.md` and are not repeated. Research date: 2026-11-27. About 20 tool calls; the live TabArena leaderboard (HF Space) did not render, so standings come from papers.

## Q1. Leaderboards at small n: which models win for classification and regression?

### Takeaway
On every 2026 benchmark found, the TabPFN line (3.5 > 3 > 2.6/2.5), then TabICLv2, beat tuned and ensembled GBDTs and MLPs on small data, for both classification and regression. But no major benchmark covers the thesis' regime of 36–500 labeled rows: TabArena says outright that it excludes n < 500. Evidence below 500 rows is thin and partly contradicts the TFM-first picture for digit-like multiclass data (the thesis' own Pen Digits 1% result, and SeBA).

### Cited Findings
- **TabArena-small (36 datasets, 500–10k training rows), Elo from the TabPFN-3.5 report:** TabPFN-3.5-Thinking 1824, TabFM+ 1806, TabPFN-3.5 1796, TabFM (D) 1753, AutoGluon 1.6 (noncommercial, 4h) 1734, TabPFN-3.5-Fast 1723, EXAONE-Tabular (D) 1708, TabPFN-3-Thinking 1693, AutoGluon 1.6 extreme 1689, TabPFN-3 (D) 1611, TabPFN-2.6 (D) 1572, TabICLv2 (D) 1553, RealMLP (T+E) 1455, TabDPT-Turbo (D) 1430, RealMLP (T) 1382, LightGBM (T+E) 1372, CatBoost (T+E) 1349, … CatBoost (D) 1305, RealMLP (D) 1212. TabM, ModernNCA, TabR, xRFM, Mitra and LimiX are not in this table — [TabPFN-3.5 Technical Report, Table 3](https://arxiv.org/pdf/2609.17895)
- **TabArena-regression (13 datasets), same report:** TabPFN-3.5-Thinking 2250, TabPFN-3.5 2103, AutoGluon 1.6 2056, TabFM+ 2055, … TabPFN-3 (D) 1784, TabPFN-2.6 1723, TabICLv2 (D) 1672, RealMLP (T+E) 1636, TabDPT-Turbo 1594, CatBoost (T+E) 1540, LightGBM (T+E) 1479. TFMs lead regression too — [TabPFN-3.5 report, Table 6](https://arxiv.org/pdf/2609.17895)
- These rankings come from Prior Labs' own technical report (self-reported). The TabPFN-3.5 report says TabPFN-3.5-Thinking ranks first in all five TabArena views. It also says TabPFN-3.5 ranks first on the 300-dataset TALENT benchmark — [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895)
- **Model sizes (overview table, as extracted from the PDF):** TabPFN-2.5 ≈ 11M/10M parameters (classification/regression), TabPFN-3 ≈ 53M/58M, TabPFN-3.5 220M (shared multitask checkpoint), TabPFN-3.5-Fast 84M. The table layout came out garbled in extraction, so treat the mapping as **partly unverified** — [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895); [TabPFN-3 report HTML](https://arxiv.org/html/2605.13986v2)
- **TabPFN-3.5 architecture details:** classification is read out by attention over one-hot training labels, regression by "a predicted distribution over fixed bins". It adds Fourier and in-context ECDF cell encodings (ECDF terms are invariant to monotone transforms). TabPFN-3.5-Plus and Thinking are API-only and proprietary — [TabPFN-3.5 report §3.1, §3.4](https://arxiv.org/pdf/2609.17895)
- **Independent snapshot (Qlik blog, 2026-09-14):** on BeyondArena tiny (<1K rows) and small (1K–10K) subsets, zero-shot TabPFN-3 and TabICLv2 rank above CatBoost, LightGBM and XGBoost even after those are tuned and ensembled. This is secondary; the exact numbers were not checked — [Qlik](https://www.qlik.com/blog/results-for-tabular-machine-learning)
- **SOTA2 small-data board (2026.05 snapshot):** TabPFN-3 Thinking 1723, AutoGluon 1.5 extreme 1641, TabPFN-3 1638, RealTabPFN-2.5 (T+E) 1598, TabPFN-2.6 1596, TabICLv2 1574. Aggregator, not checked against the primary source — [SOTA2](https://www.sota2.com/research/sota/tabular-prediction-on-tabarena-small-full-681-tasks)
- **TabICLv2 (ICML 2026, ~28M parameters):** untuned, it beats RealTabPFN-2.5 (tuned, ensembled, fine-tuned on real data) on TabArena and TALENT. In the **16-training-sample few-shot setting it "comes second to RealTabPFN-2.5"**. Its regression head predicts 999 quantiles trained with pinball loss. Preliminary experiments favored quantiles over MSE and bins — [TabICLv2 paper](https://arxiv.org/html/2602.11139); [PMLR](https://proceedings.mlr.press/v306/qu26a.html)
- **The original TabArena paper puts n < 500 out of scope:** "We explicitly leave for future work … few-shot predictions, or very small data (e.g., less than 500 training samples)". Its findings: "(C) Tabular foundation models dominate for small data … even without tuning; (D) Ensemble pipelines leveraging various models are the state-of-the-art". In v0.1, after post-hoc ensembling, TabM, LightGBM and RealMLP were the top three. Without ensembling each of the three falls below CatBoost — [TabArena](https://arxiv.org/pdf/2506.16791)
- **TabPFN-3 report:** TabPFN-3 is +72 Elo over RealTabPFN-2.5 (T+E) on the full TabArena, and Thinking is >200 Elo above any non-TabPFN model. The report lists TabM, ModernNCA, xRFM, LimiX and Mitra as baselines, but their Elo values were not in the extracted text — [TabPFN-3 report](https://arxiv.org/html/2605.13986v2)
- **LimiX-2M / LimiX-16M (Stable AI, self-reported):** OpenML-CC18 mean AUC LimiX-16M 0.939, LimiX-2M 0.935, TabPFN-v2 0.929. In the original LimiX table: LimiX-16M 0.923, TabPFN-v2 0.910, Mitra 0.897, CatBoost 0.895, LightGBM 0.893. Neither is compared to TabPFN-3/3.5 — [LimiX-2M](https://arxiv.org/abs/2606.04485); [LimiX](https://arxiv.org/pdf/2509.03505)
- **Mitra** was weak at small n in an independent fine-tuning study: <1K-row zero-shot ACC 0.4334, against 0.83 for TabPFN, TabICL and TabDPT — [Tanna et al. 2026](https://arxiv.org/html/2601.09654v1)
- **TabPrep (2026):** on the two TabArena tasks with fewer than 1,000 samples, TabPFN-2.5 scored best, while TabM led on a medium-size dataset (snippet-level only) — [TabPrep](https://arxiv.org/pdf/2606.02384)
- **Few-shot digits counter-evidence (already in the earlier report):** in SeBA, TabPFN (version unclear) scores 55.74% on 1-shot optical digits, against kNN 65.60 and STUNT 76.94 — [SeBA](https://arxiv.org/abs/2605.08519)
- **Thesis-internal:** on Pen Digits 1% (59 labels), TabM RankUp-CLS reaches 0.893 F1 against TabPFN-3.5 0.873. On NHANES and Superconductivity, frozen TabPFN-3.5 is the strongest model (from the task brief).

### Inferences
- Default backbone ranking for n ≤ 500, by task:
  - Regression (Superconductivity): TabPFN-3.5 > TabPFN-3 ≈ TabICLv2 > RealMLP/TabM (T+E) > GBDTs.
  - Ordinal (NHANES): same ordering, since it is decoded as regression or classification.
  - Multiclass with geometric structure (Pen Digits 1%): it is open whether a TFM wins. A deep model (TabM) trained with an SSL objective already beats the TFM there, consistent with SeBA.
- TabFM/TabFM+ and EXAONE-Tabular appear above TabICLv2 on TabArena-small. Their open-weight status and T4 feasibility were not checked.
- TabICLv2 is the natural second TFM for an ensemble. It is open, small (28M), fast, and has a different prior (it is strong where RealTabPFN is weaker) and a different regression head (quantiles). That makes it a source of diversity.

### Gaps
- No benchmark found that reports results at ≤ 500 labeled rows for TabPFN-3.5, TabICLv2, TabM, RealMLP and CatBoost together. TabArena excludes this regime explicitly.
- TabArena Elo for TabM, ModernNCA, TabR, xRFM, Mitra and LimiX in 2026 could not be read: the HF Space did not render, and these models are absent from the TabPFN-3.5 small table.
- Mitra-v2 report (arXiv 2609.04540) not read.

## Q2. Fine-tuning foundation models: full vs PEFT, small-n results, overfitting, cost

### Takeaway
At < 1K rows, the evidence says fine-tuning usually fails to help and full SFT often hurts: TabICL collapses badly, TabPFN loses about 0.01. Prior Labs itself warns against it below about 1,000 rows. Of the light options, meta-learning/episodic fine-tuning, LoRA, and DiagScale (≈0.003–0.03% of parameters) are the safe ones. At 1% labels (36–150 rows), plain supervised fine-tuning is a poor backbone choice. Fine-tuning becomes plausible only at 30% of Superconductivity (~4.5k rows).

### Cited Findings
- **Official TabPFN fine-tuning:** `FinetunedTabPFNClassifier` / `FinetunedTabPFNRegressor`, defaults `epochs=30`, `learning_rate=1e-5`, 10% internal validation split with early stopping (patience 8), DDP via torchrun. Quote: "On very small datasets (< 1000 rows), the risk of overfitting often outweighs adaptation benefits." The docs mention TabPFN-3 and 3.5 checkpoints and describe no PEFT option — [Prior Labs docs](https://docs.priorlabs.ai/capabilities/fine-tuning)
- **On Finetuning Tabular Foundation Models (TabPFNv2, ~7M parameters):** compares Full, LoRA, last layers, Emb+LN+Head, and numeric embeddings. The PEFT–full gap is small, and full fine-tuning converges fastest, so it is "the most practical". Example (wine, phoneme): No-FT 0.7865/0.8837, LoRA 0.8024/0.8919, Full 0.7979/0.8925, Full-ensemble 0.8060/0.9013. TabM-mini scores 0.7908/0.8798 and MNCA 0.7879/0.8810. On KDDCup09_upselling, No-FT (0.8109) is the best single model. No overfitting was seen on these medium-size datasets (~15K rows on average), but runs were unstable on TabReD and degraded on Sberbank. Learning rate grid 5e-6 to 5e-4, 1024 query rows per step. Mechanism: after fine-tuning, query-key similarity tracks target similarity better (retrieval-like) — [Rubachev et al.](https://arxiv.org/html/2506.08982v2)
- **Six TFMs, <1K-row bin (ACC):**

  | Model | Zero-shot | Meta | SFT | PEFT-SFT |
  |---|---|---|---|---|
  | TabPFN | 0.8325 | 0.8336 | 0.8216 | not run |
  | TabICL | 0.8301 | 0.7912 | 0.6746 | 0.7957 |
  | TabDPT | 0.8333 | 0.8224 | 0.8227 | 0.8269 |
  | Mitra | 0.4334 | 0.6417 | 0.5625 | 0.5244 |

  Quote: "on small datasets (<1K), zero-shot inference remains clearly superior, as most models overfit when fine-tuned." SFT also worsens calibration (TabICL ECE 0.0219 → 0.0768), while TabPFN stays calibrated. Possible copy errors in Tables 3 and 4 — [Tanna et al., arXiv 2601.09654](https://arxiv.org/html/2601.09654v1)
- **TuneTables (TabPFN v1):** context tuning did not improve on TabPFN below 1,000 samples, attributed to overfitting — [TuneTables](https://arxiv.org/pdf/2402.11137)
- **TabICL** ships `FinetunedTabICLClassifier`, with multi-GPU via torchrun. No published few-shot numbers were found — [tabicl docs](https://tabicl.readthedocs.io/en/stable/tutorials/finetune_classifier.html). The TabICLv2 paper does not evaluate fine-tuning — [TabICLv2](https://arxiv.org/html/2602.11139)
- **DiagScale (Ning et al., Oct 2026):** a diagonal query-key similarity update that trains 0.003–0.03% of parameters and gives gains comparable to full fine-tuning across three backbones. Greedy selection over 96 configurations reduces error 2.4%, while uniform averaging *increases* error. Context expansion gives no consistent gain. No size-stratified results are on the abstract page — [arXiv 2610.12005](https://arxiv.org/abs/2610.12005)
- **TabTune** recommends LoRA dropout 0.05–0.2 to prevent adapter overfitting and notes sharp drops when other TFMs are fine-tuned on small data — [TabTune](https://arxiv.org/pdf/2511.02802)
- **Cost:** fine-tuning TabPFNv2 took 74–1777 s versus 1–36 s for no fine-tuning on 15K-row-scale datasets, on an 80 GB GPU limited to ~1M cells — [Rubachev et al.](https://arxiv.org/html/2506.08982v2). TabPFN-3.5 is 220M parameters (see Q1), so full fine-tuning on a 16 GB T4 is **unverified and likely memory-bound**. TabICLv2 (28M) and TabPFN-2.5 (~11M) are lighter.

### Inferences
- Rank of fine-tuning options for this thesis, best first:
  1. No fine-tuning, ensemble of preprocessing/config variants with greedy selection on validation (Ning et al.).
  2. DiagScale or LoRA with an anchor (KL to frozen) and early stopping.
  3. Episodic/meta fine-tuning on the labeled set.
  4. Full SFT, only for Superconductivity 30%.
- Full SFT at 36–150 labels is contraindicated by every source.
- Fine-tuning a smaller TFM (TabPFN-2.5 or TabICLv2) is more feasible on a T4 than fine-tuning TabPFN-3.5. The fine-tuned smaller model could then be ensembled with frozen TabPFN-3.5.

### Gaps
- No measured VRAM figure for fine-tuning TabPFN-3/3.5 on a 16 GB GPU.
- No fine-tuning study at ≤ 500 rows for regression or ordinal targets.
- DiagScale code availability and per-size results unknown.

## Q3. Ensembling and stacking across TFMs and deep models at small n

### Takeaway
Cross-model ensembles are the state of the art on TabArena. AutoGluon 1.5/1.6 sits just below TabPFN-3.5 and above TabPFN-3 default on the small slice. But small validation sets make ensemble weights overfit, and naive uniform averaging can hurt. For 36–600 labels, the safe options are a greedy (Caruana) ensemble of a few diverse members, or a simple average of 2–3 strong members chosen on paired multi-seed validation.

### Cited Findings
- "Ensemble pipelines leveraging various models are the state-of-the-art for tabular data, but the best individual models do not contribute equally". The cross-model ensemble weights favor "models overfitting the validation data … such as ModernNCA and RealMLP" — [TabArena](https://arxiv.org/pdf/2506.16791)
- AutoGluon 1.6 (4h) reaches Elo 1689–1734 on TabArena-small, against TabPFN-3.5 at 1796 and TabPFN-3 (D) at 1611 — [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895)
- Fully fine-tuned TabPFNv2 ensembles beat single fine-tuned models on all four small datasets (e.g. phoneme 0.9013 vs 0.8925) — [Rubachev et al.](https://arxiv.org/html/2506.08982v2)
- Greedy selection over a TFM configuration pool: −2.4% error. Uniform averaging increases error — [Ning et al.](https://arxiv.org/abs/2610.12005)
- Kaggle practitioner writeup: TFMs stack well with trees because of a different inductive bias (not peer-reviewed) — [Kaggle PS S6E10 1st place](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/1st-place-tfms-and-llms-with-tabular-data)
- TabFM uses non-negative least squares to stack its multi-view outputs — [TabFM](https://arxiv.org/pdf/2609.37959)

### Inferences
- Candidate ensemble: TabPFN-3.5 + TabICLv2 (different prior and different regression head) + the SSL-trained TabM. TabM is the only member that actually uses the unlabeled rows, and it is the Pen Digits winner. Weights should come from mean validation across 3 seeds with the weights constrained, not free-form stacking.
- This is also a clean way to inject SSL gains while keeping the TFM floor: the ensemble falls back to the TFM when the SSL member is weak.

### Gaps
- No published evidence of cross-model ensemble gains specifically at ≤ 500 rows.
- No TabPFN + TabICL + TabM ensemble study found.

## Q4. Retrieval/kNN architectures (TabR, ModernNCA, LoCalPFN): do they exploit unlabeled rows?

### Takeaway
No retrieval architecture found uses unlabeled rows natively. TabR, ModernNCA and LoCalPFN all retrieve from *labeled* candidates. Their relevance to the thesis is as a design template for adding unlabeled rows: retrieve labeled plus pseudo-labeled neighbours, or build a graph over labeled ∪ U. That template is the EGPR idea from the earlier report.

### Cited Findings
- **LoCalPFN (NeurIPS 2024):** uses the kNN of each query as TabPFN context and fine-tunes end to end on retrieved sets. It reported state of the art on 95 TabZilla datasets — [Retrieval & Fine-Tuning for In-Context Tabular Models](https://arxiv.org/abs/2406.05207). It was critiqued for relying on a fixed pretrained representation and being designed for TabPFN's small-data regime — [Localized TabICLv2](https://arxiv.org/pdf/2608.16429)
- After fine-tuning, TabPFNv2 behaves more like a retrieval model, with query-key similarity aligned to target similarity — [Rubachev et al.](https://arxiv.org/html/2506.08982v2)
- ModernNCA tends to overfit validation and is over-weighted in TabArena ensembles — [TabArena](https://arxiv.org/pdf/2506.16791)
- Ning et al.: context construction and retrieval give no consistent gain, except attention-guided retrieval on some large tables — [arXiv 2610.12005](https://arxiv.org/abs/2610.12005)

### Inferences
- **Unverified (from model design, not a source found here):** TabR and ModernNCA compute neighbours over the training set, which needs labels for the value/label term. Plugging unlabeled rows in as pseudo-labeled candidates would be a new SSL variant. ModernNCA's soft-NCA loss is structurally close to label propagation, so it is a cheap host for a graph or consistency term.
- On Pen Digits, kNN-style geometry beats TFMs in the 1-shot regime (SeBA, Q1). A retrieval head over TFM or TabM embeddings is the most direct architecture-level fix.

### Gaps
- Did not find any paper applying TabR or ModernNCA with unlabeled or pseudo-labeled candidates.
- 2025–2026 ModernNCA and TabR standings at small n not retrieved.

## Q5. Architectures natively suited to ordinal targets

### Takeaway
No tabular foundation model or 2024–2026 tabular deep model with a native ordinal head (CORN, CORAL, cumulative-link) was found. The practical native-ordinal route is distributional decoding:
- TabPFN regression outputs a bar distribution over fixed bins.
- TabICLv2 outputs 999 quantiles.
- Either one converts to per-level probability mass between cutoffs, then to an expected value, then to validation-tuned thresholds for QWK.

### Cited Findings
- TabPFN-3.5 regression is "a predicted distribution over fixed bins". Classification reads out over one-hot training labels — [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895)
- TabICLv2 predicts 999 quantiles (0.001–0.999) with pinball loss and offers full-distribution reconstruction — [TabICLv2](https://arxiv.org/html/2602.11139)
- TFMs (TabPFN/TabICL variants) take the top three average ranks for conditional density estimation on 39 datasets — [CDE benchmark](https://arxiv.org/pdf/2603.26611)
- ScoringBench's "ordinal" refers to a ranking protocol, not ordinal targets — [ScoringBench](https://arxiv.org/pdf/2603.29928)
- TabPFN-3.5's ECDF and Fourier encodings target ordinal-encoded *features*, not targets — [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895)

### Inferences
- For NHANES:
  - TFM backbone: treat the label as regression, take the bar/quantile distribution, then integrate the mass per level.
  - Deep backbone (TabM): replace the softmax with a CORN/CORAL head over the k ensemble members.
  - CORN/CORAL is established in the general literature (Shi et al., Cao et al., pre-2024), but **no 2024–2026 tabular benchmark of it was found**.
  - Comparing classification-mode TabPFN, regression-mode TabPFN, and TabM-CORN is itself a modest contribution.

### Gaps
- No source on CORN/CORAL heads combined with TabM, RealMLP or TFMs. No ordinal TFM benchmark.

## Q6. Which backbone should host SSL objectives?

### Takeaway
Two hosts, chosen by task.
- **NHANES and Superconductivity:** the frozen TFM should stay the predictor. SSL should act at the context or post-hoc level (earlier report), because weight-level fine-tuning at 1% overfits and the TFM already dominates.
- **Pen Digits 1%:** the best host is a trainable ensemble-MLP (TabM, k=32) carrying consistency, pseudo-label or ranking losses. Its input should be raw features plus frozen TFM out-of-fold embeddings and/or TFM predictive probabilities, so the TFM prior is inherited. This is the only route where unlabeled rows actually flow into gradients.
- The final model should be a validation-selected ensemble of this TabM-SSL and the TFM.

### Cited Findings
- TabM (ICLR 2025): parameter-efficient ensembling. Input must be a single tensor, so embeddings are allowed — [yandex-research/tabm](https://github.com/yandex-research/tabm)
- TabM is the top single model after post-hoc ensembling on TabArena v0.1 — [TabArena](https://arxiv.org/pdf/2506.16791)
- TabPFN-3 row embeddings come from the outputs of the in-context layers, extracted per CV fold on held-out rows. Evidence that they help is qualitative: PCA plots show rows clustering by class — [TabPFN-3 report §3.6](https://arxiv.org/html/2605.13986v2)
- TabPFN v2 encoder embeddings are 192-dimensional (used in TIME) — [TIME](https://arxiv.org/pdf/2506.00813)
- Fine-tuning TFMs at <1K rows mostly hurts — [Tanna et al.](https://arxiv.org/html/2601.09654v1); [Prior Labs](https://docs.priorlabs.ai/capabilities/fine-tuning)
- Thesis-internal: an MLP student on frozen TabPFN embeddings showed no gain over the teacher, while TabM RankUp-CLS beat TabPFN-3.5 on Pen Digits 1% (task brief).
- No paper was found that combines TabM with TFM embeddings for SSL or stacking (search returned nothing).

### Inferences
- Ranked backbone recommendation:
  1. **Frozen TabPFN-3.5 + context-level SSL (CF-MIC) + small greedy ensemble with TabICLv2.** Primary for NHANES and Superconductivity at every label fraction.
  2. **TabM (k=32) with RankUp/FixMatch-style losses, input = raw features ⊕ OOF TabPFN embeddings ⊕ TabPFN log-probs, plus a KL-to-TFM anchor.** Primary for Pen Digits 1%. Possible reason the earlier MLP student failed (unverified): it was trained only to mimic the teacher. A TabM host with its own SSL loss on raw geometry plus TFM features can exceed the teacher, and TabM RankUp already does on raw features alone.
  3. **Light adaptation (DiagScale or LoRA + consistency + KL anchor) of TabPFN-2.5 or TabICLv2.** Optional, for 10–30%. Avoid TabPFN-3.5 full fine-tuning on a T4.
  4. **Retrieval head (ModernNCA-style) over TFM embeddings with pseudo-labeled candidates.** Exploratory, overlaps with EGPR.
- Ordinal: use a CORN head on TabM for NHANES. Use bar/quantile-mass decoding on the TFM. Compare both under QWK.
- Expected regime pattern (inference): the SSL host matters most at 1%, and at 30% the TFM alone is likely the ceiling.

### Gaps
- No direct evidence that TFM-embedding inputs improve TabM under SSL. This must be tested; a feature-only ablation (raw vs raw+emb vs raw+emb+probs) is the minimum.
- No benchmark of TabM-SSL vs TFM-SSL in the same protocol was found.
