# MP 10: Data Science Interpretability & Metrics Scoring
**Author:** Barak Snir (Team 2, Solo — CIS 731)  
**Track & Dataset:** Predictive / Multimedia (Audio) / VDB Track (`vocadito`, Zenodo record 5578807, v3; CC-BY-4.0)  
**Environment:** Pinned CPU DevContainer (`python==3.10.13`, `torch==2.2.1`, `transformers==4.38.2`, `faiss-cpu==1.8.0`, `mlflow==2.11.1`, `pytest==8.1.1`)  
**Evaluation Separation:** All graded metrics run strictly on `gold_adjudicated.jsonl` ($n=50$, `source=gold`). The expanded weak-supervision pool (`silver_pool_expanded.jsonl`, $n=1{,}076$, `source=silver`) is advisory only (`grading_eligible=False`).

---

## Metric Derivations

### 1. Multiclass Classification Metrics ($n=50$ Gold, RAG-KNN $k=5$)
Six of the eight locked contour classes are populated in `gold_adjudicated.jsonl` (`static` and `undetermined` have zero support and zero predictions). From the $n=50$ confusion matrix (19 diagonal true positives, 31 misclassifications):

| Class | TP | Pred | Support | Precision ($P_c$) | Recall ($R_c$) | $F_{1,c} = \frac{2\text{TP}_c}{\text{Pred}_c + \text{Support}_c}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch` | 3 | 9 | 6 | $3/9 = 0.333$ | $3/6 = 0.500$ | $6/15 = 0.400$ |
| `ascending` | 1 | 2 | 9 | $1/2 = 0.500$ | $1/9 = 0.111$ | $2/11 = 0.182$ |
| `descending` | 3 | 4 | 7 | $3/4 = 0.750$ | $3/7 = 0.429$ | $6/11 = 0.545$ |
| `mixed` | 1 | 1 | 4 | $1/1 = 1.000$ | $1/4 = 0.250$ | $2/5 = 0.400$ |
| `undulating` | 5 | 11 | 14 | $5/11 = 0.455$ | $5/14 = 0.357$ | $10/25 = 0.400$ |
| `valley` | 6 | 23 | 10 | $6/23 = 0.261$ | $6/10 = 0.600$ | $12/33 = 0.364$ |

* **Micro-$F_1$ (= Accuracy):** $\frac{\sum_c \text{TP}_c}{n} = \frac{19}{50} = 0.380$.
* **Macro-$F_1$ (6 populated classes):** $\frac{1}{6}(0.400 + 0.182 + 0.545 + 0.400 + 0.400 + 0.364) = 0.382$ (deterministic `LABEL_SPACE` tie-breaking in `harness.evaluate` yields `0.3804`).
* **Weighted-$F_1$:** $\frac{1}{50}\sum_c n_c F_{1,c} = 0.374$ (`0.3755` under harness tie-breaking).

### 2. Imbalance Counterexample (Accuracy vs. Macro-$F_1$ Ranking Reversal)
On a shared $N=50$ imbalanced split (45 majority, 5 minority), a majority-class collapser (**Model A**) outranks a class-balanced logistic classifier (**Model B**) on Accuracy, while Macro-$F_1$ reverses the ranking:

| Classifier | $N_{\text{maj}}$ / $N_{\text{min}}$ | Accuracy | Majority $F_1$ | Minority $F_1$ | Macro-$F_1$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Model A (Majority Baseline) | 45 / 5 | **0.9000** | 0.9474 | 0.0000 | 0.4737 |
| Model B (Balanced Logistic) | 45 / 5 | 0.8800 | 0.9302 | **0.5714** | **0.7508** |

Accuracy weights every instance equally ($45/50 > 44/50$), masking complete minority failure ($F_{1,\text{min}} = 0$); Macro-$F_1$ weights both classes equally and rewards Model B's minority recall.

### 3. Retrieval Metrics & ASR WER Scope
For a ranked top-$k$ list with binary relevance $r_i \in \{0, 1\}$ (`silver_label == gold_trope`):
* $\text{P@}k = \frac{1}{k}\sum_{i=1}^k r_i$, $\text{Recall@}k = \frac{\sum_{i=1}^k r_i}{\min(k, |\text{Rel}|)}$, $\text{MRR} = \frac{1}{\text{rank}_1}$, and $\text{nDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}$ where $\text{DCG@}k = \sum_{i=1}^k \frac{r_i}{\log_2(i+1)}$.
* **Worked Gold Query (`vocadito_20:A1:w0000`, gold=`ascending`):** Top-5 retrieved silver labels are `[ascending, valley, valley, valley, valley]` ($r = [1, 0, 0, 0, 0]$; $\text{IDCG@}5 = 2.9485$ since $>5$ `ascending` chunks exist in the silver index). Thus $\text{P@}5 = 0.200$, $\text{Recall@}5 = 0.200$, $\text{MRR} = 1.000$, and $\text{nDCG@}5 = \frac{1.000}{2.9485} = 0.339$. By contrast, `vocadito_1:A2:w0030` ($r = [0, 0, 0, 0, 1]$) shares $\text{P@}5 = 0.200$ but drops to $\text{MRR} = 0.200$ and $\text{nDCG@}5 = \frac{0.3869}{2.9485} = 0.131$.
* **WER Definition (VDB Track Note):** This project is locked to the VDB track, so NIST OpenASR 2020 Whisper-vs.-AssemblyAI WER runs are out of scope. Formally, $\text{WER} = \frac{S + D + I}{N}$ (substitutions, deletions, insertions over $N$ reference words); WER can exceed $100\%$ because insertions $I$ are unbounded relative to $N$.

---

## Harness and Contracts
The scoring package (`harness/evaluate.py`) exposes `evaluate(model, X, y, *, labels=None, source="gold", grading_eligible=True)`, `compute_ece(probs, y_true_idx, n_bins)`, and `validate_proba(probs)` guarded by `deal` contracts for the grader to check by hand or automatically:
* **Preconditions (`@deal.pre`):** Non-empty equal-length `(X, y)`, `n_bins >= 2`, valid finite non-negative probability matrices whose rows sum to $1.0$ within $10^{-6}$, and a strict silver guard raising `PreContractError` if `source == "silver"` and `grading_eligible == True`.
* **Postconditions (`@deal.post` / `@deal.ensure`):** All scalar metrics (`accuracy`, `micro_f1`, `macro_f1`, `weighted_f1`, `ece_10`, `ece_15`, `brier_top1`) bounded in $[0, 1]$, and confusion-matrix entries non-negative and summing to $n$.
* **Unit-Test Coverage (`tests/test_harness.py`):** All **5/5 `pytest` tests pass** (valid probabilistic model verification, silver-guard rejection, empty-input rejection, malformed/negative probability rejection, and zero-ECE sanity check). Verified on `gold_adjudicated.jsonl` ($n=50$), `RAGKNNClassifier(k=5)` returns `accuracy=0.3800`, `macro_f1=0.3804`, `weighted_f1=0.3755`, `ece_10=0.2820`, `ece_15=0.2820`, and `brier_top1=0.2601`.

---

## Interpretability Analyses

### 1. Global Permutation Importance (50 Repeats on CPU)
Permuting each of the 37 histogram features (12 pitch-class bins `pc_0..pc_11` + 25 interval bins `iv_-12..iv_+12`) on `X_gold` reveals a structural shortcut:

![Global Permutation Importance — RAG-KNN (k=5) on n=50 Gold](fig_permutation_importance.png)

* **Absolute Pitch-Class Dominance:** Although melodic contour is transposition-invariant, 7 of the top 10 features are absolute pitch classes led by `pc_1` ($\Delta\text{Macro-}F_1 = +0.1341 \pm 0.0369$), followed by `iv_-1` ($+0.0408 \pm 0.0384$), `pc_3` ($+0.0394 \pm 0.0342$), and `pc_7` ($+0.0294 \pm 0.0295$). FAISS partially matches singer register/key rather than pure relative pitch trajectory.
* **Bag-of-Intervals Distortion:** Major-third leaps show *negative* importance (`iv_-4`: $-0.0462 \pm 0.0220$; `iv_+4`: $-0.0284 \pm 0.0127$), indicating that orderless interval histograms create false-neighbor collisions when isolated leaps occur at different phrase positions.

### 2. Local Retrieval-Based Explanations (31 Misclassifications; Top 12 Audited)
Inspecting the top 12 highest-confidence errors (full log in `error_analysis_misclassifications.csv`) isolates three failure mechanisms:
1. **Same-Clip Sliding-Window Leakage & Silver Propagation:** High-confidence errors ($0.60\text{--}0.82$) routinely retrieve adjacent stride-3 windows or the alternate annotator (`A1`/`A2`) from the exact same song and inherit MP 9 weak-supervision errors—e.g., `vocadito_9:A1:w0000` (gold `ascending` $\rightarrow$ predicted `undulating`, conf `0.815`, top-4 neighbors from `vocadito_9` at cosine $0.80\text{--}0.91$) and boundary exemplar `vocadito_3:A2:w0030` (gold `undulating` $\rightarrow$ predicted `valley`, conf `0.807` via `w0033`/`w0027` at $0.95\text{--}0.97$).
2. **Cross-Clip `valley` Majority Outvoting:** On `vocadito_20:A1:w0000` (gold `ascending`), the #1 neighbor is correct (`vocadito_20:A2:w0000`, `0.92`), but four cross-clip `valley` neighbors ($0.85\text{--}0.87$) outvote it 4-to-1, explaining why `valley` absorbs 23/50 predictions.
3. **Duplicate Index Rows:** `vocadito_1:A2:w0030` retrieved `vocadito_1:A1:w0027` (`0.98`) and `vocadito_1:A1:w0030` (`0.92`) twice each, revealing duplicate entries in `silver_pool_expanded.jsonl` that double-weighted erroneous `arch` votes—a concrete data-scrubbing fix for HW 12.

---

## Calibration and Statistical Comparison

### 1. Post-Hoc Calibration & Bin Sensitivity ($n=50$ Gold, 4-Fold Stratified OOF)
Out-of-fold calibration prevents in-sample overfitting (4 folds so the smallest class `mixed`, $n=4$, appears in every fold; learned temperatures `[0.292, 0.318, 0.292, 0.371]`, mean $T = 0.318$):

![Reliability Diagrams (10 bins vs. 15 bins)](fig_calibration_reliability.png)

| Method | ECE (10 bins) | ECE (15 bins) | Top-1 Brier | Multiclass NLL |
| :--- | :---: | :---: | :---: | :---: |
| RAG-KNN ($k=5$) Uncalibrated | 0.2820 | 0.2820 | 0.2601 | 7.3631 |
| **RAG-KNN ($k=5$) Temp-Scaled** | **0.2040** | **0.2328** | **0.2279** | **1.7384** |
| RAG-KNN ($k=5$) Isotonic | 0.2101 | 0.2557 | 0.2663 | 2.6071 |

Temperature scaling cuts 10-bin ECE by $27.7\%$, top-1 Brier by $12.4\%$, and NLL by $76.4\%$ (eliminating hard-zero probabilities on unseen classes). Non-parametric isotonic regression overfits $\sim 37$ training rows per fold, worsening top-1 Brier (`0.2663`). Uncalibrated ECE is invariant across 10 vs. 15 bins (`0.2820`) because $k=5$ vote shares cluster near multiples of $0.20$, whereas continuous calibrated probabilities fragment across sparse 15-bin partitions ($+0.029$ ECE for Temp-Scaled).

### 2. Pre-Registered Paired Comparisons ($B=10{,}000$) & Benjamini–Hochberg FDR
Six paired hypotheses (`H1`–`H6`) were pre-registered before running inference on `gold_adjudicated.jsonl` ($n=50$). Paired bootstrap ($B=10{,}000$) is used because Macro-$F_1$ and ECE are non-linear aggregate statistics (with exact McNemar's test as a companion check on paired accuracy), controlled via Benjamini–Hochberg FDR at $q=0.05$.

**Assumptions & Caveats:** Paired bootstrap and McNemar's test assume paired evaluations on identical i.i.d. items; because multiple gold windows can originate from the same `vocadito` recording, effective sample size may be slightly below $n=50$ (making CIs mildly optimistic). Benjamini–Hochberg FDR control assumes independent or positively regression-dependent (PRDS) test statistics across the $m=6$ comparisons sharing `gold_adjudicated.jsonl`.

| ID | Model A vs. Model B | Metric | A | B | $\Delta$ (95% CI) | $p_{\text{raw}}$ | $p_{\text{BH}}$ | Sig ($q<0.05$) | McNemar $p$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| H1 | RAG-KNN ($k=5$) vs. MP7 Prototype | Macro-$F_1$ | 0.380 | 0.241 | $+0.139$ $[-0.025, 0.291]$ | 0.1088 | 0.1632 | False | 0.4807 |
| H2 | RAG-KNN ($k=5$) vs. RAG-KNN ($k=10$) | Macro-$F_1$ | 0.380 | 0.270 | $+0.111$ $[-0.034, 0.241]$ | 0.1836 | 0.2068 | False | 1.0000 |
| **H3** | **RAG-KNN ($k=3$) vs. RAG-LLM ($k=10$)** | **Macro-$F_1$** | **0.370** | **0.123** | **$+0.247$ $[0.078, 0.397]$** | **0.0016** | **0.0048** | **True** | **0.0075** |
| **H4** | **RAG-KNN ($k=3$) vs. MP7 Fixed-Demo LLM** | **Macro-$F_1$** | **0.370** | **0.000** | **$+0.370$ $[0.209, 0.508]$** | **0.0002** | **0.0012** | **True** | **<0.0001** |
| H5 | RAG-KNN ($k=3$) vs. MP7 Prototype | Macro-$F_1$ | 0.370 | 0.241 | $+0.128$ $[-0.017, 0.263]$ | 0.0912 | 0.1632 | False | 0.4545 |
| H6 | Uncalibrated vs. Temp-Scaled ($k=5$) | ECE-10 | 0.282 | 0.204 | $+0.078$ $[-0.033, 0.160]$ | 0.2068 | 0.2068 | False | N/A |

Only large effects (`H3`, `H4`: RAG-KNN beating both CPU `Qwen1.5-1.8B-Chat` systems) survive BH FDR control. Moderate gains (`H1`, `H2`, `H5`, `H6`) remain directional but statistically inconclusive at $n=50$.

---

## Power, Stability, and Cohort Stratification

### 1. Silver-Pool Power Curve (CI Width vs. $n$, `grading_eligible=False`)
Subsampling leave-one-out RAG-KNN ($k=5$) predictions on `silver_pool_expanded.jsonl` quantifies estimation uncertainty as a function of sample size:

![Small-n Uncertainty: 95% CI Width vs. Sample Size n](fig_power_ci_width.png)

| Subsample $n$ | Advisory Macro-$F_1$ (95% CI) | Macro-$F_1$ CI Width | Accuracy CI Width |
| :---: | :---: | :---: | :---: |
| 25 | 0.2569 $[0.1357, 0.3674]$ | 0.2316 | 0.4000 |
| **50 (Gold Size)** | **0.3762 $[0.2293, 0.4835]$** | **0.2542** | **0.2800** |
| 100 | 0.3344 $[0.2645, 0.4003]$ | 0.1359 | 0.1902 |
| 250 | 0.3318 $[0.2590, 0.3983]$ | 0.1393 | 0.1320 |
| 500 | 0.3302 $[0.2806, 0.3714]$ | 0.0909 | 0.0860 |
| 1,000 | 0.3326 $[0.3003, 0.3642]$ | 0.0638 | 0.0600 |

### 2. Cohort Stratification ($n=50$ Gold) & Small-$n$ Limits
Stratifying `gold_adjudicated.jsonl` across MP 9 event-time progression cohorts yields: **Early ($t=0\text{--}2$, $n=18$):** Acc `0.5000`, Macro-$F_1$ `0.5354`; **Mid ($t=3\text{--}5$, $n=20$):** Acc `0.3000`, Macro-$F_1$ `0.3207`; **Late ($t=6\text{--}9$, $n=12$):** Acc `0.3333`, Macro-$F_1$ `0.3028`. A Pearson chi-square test finds **no statistically significant cohort accuracy disparity** ($\chi^2 = 1.7544,\; p = 0.4159$).

**What $n \le 50$ Cannot Support:** With a Macro-$F_1$ 95% CI width of $\approx 0.25$ at $n=50$, the gold set cannot support (1) detecting moderate model or hyperparameter gains ($\Delta < 0.15$, such as $k=5$ vs. $k=10$ or temperature-scaling ECE drops), (2) per-class claims on rare contours (`mixed` $n=4$, `static`/`undetermined` $n=0$), or (3) fine-grained per-cohort drift claims ($n=12\text{--}20$ per stratum). Resolving $\Delta \approx 0.08\text{--}0.10$ reliably requires $n \ge 250\text{--}500$ adjudicated items.

---

## GenAI Audit
Yes — the Generative AI Kit (v3.3) was used under the "Grammarly on Steroids" policy to structure the `harness/` `deal` contracts and `pytest` suite, resolve DevContainer `mlflow`/`packaging`/`pytest` dependency pins, scaffold calibration and $B=10{,}000$ paired-bootstrap/BH code, and synthesize this report strictly from verified notebook outputs (`results.json`, `error_analysis_misclassifications.csv`, and `pytest` logs). All gold labels remain 100% human-adjudicated from MP 9, and every numeric claim traces directly to raw files. The complete interaction log is attached in `GenAI.pdf`.