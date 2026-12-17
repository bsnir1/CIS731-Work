# CIS 731 Final Project Technical Report (HW 12 — Revised)
## Reproducible Melodic-Contour Classification and Retrieval on Vocadito

**Author:** Barak Snir (Team 2 — Solo CIS 731)  
**Taxonomy Coordinates (3×5×5):** Predictive Analytics | Multimedia (Audio) | VDB Track (Locked at PS 4)  
**Git Tag & Commit:** `hw12-final` (verified at `4dcdabbaab53`)  
**Environment:** Digest-Pinned CPU DevContainer (`pytorch/pytorch@sha256:11691e035a3651d25a87116b4f6adc113a27a29d8f5a6a583f8569e0ee5ff897`)

---

## Problem, Data, and Provenance

### Abstract & Problem Statement
Monophonic singing-voice analysis requires mapping short vocal phrases into interpretable melodic-contour classes without relying on copyrighted lyrics or GPU-only large language models. This project implements an end-to-end, CPU-reproducible OSEMN vector-database (VDB) pipeline over the `vocadito` solo singing corpus (Zenodo record 5578807, v3) [1] to classify 12-note melodic windows ($\le 30.0\text{ s}$) into eight locked contour classes (`valley`, `undulating`, `arch`, `descending`, `ascending`, `mixed`, `static`, `undetermined`). Across PS 4 through HW 12, we compare fixed-demonstration few-shot LLMs (`Qwen/Qwen1.5-1.8B-Chat`) [10], retrieval-augmented LLMs, embedding-prototype baselines, and similarity-weighted `RAG-KNN` over 37-dimensional L2-normalized pitch-class and semitone-interval histograms (`pc12-int25-v1`), enforcing formal `deal` design-by-contract invariants, 4-fold out-of-fold (OOF) post-hoc calibration [4], [5], pre-registered Benjamini–Hochberg (BH) multiple-testing control [6], [7], [8], PS 11 ethics guardrails, MLflow lineage tracking, and PSI/KS drift monitoring on a strict CPU baseline.

### Track, Related Work, & Models Surveyed vs. Run
The project is locked to the **VDB Track** (established at PS 4; no live ASR broadcast capture). Our architecture integrates exact inner-product vector retrieval via FAISS (`IndexFlatIP` wrapped in `IndexIDMap` for cosine equivalence on L2-normalized vectors) [2], retrieval-augmented classification [3], post-hoc temperature scaling vs. isotonic regression for top-label calibration [4], [5], paired bootstrap resampling ($B = 10,000$) and exact McNemar's test with BH FDR control ($m = 6$, $q < 0.05$) [6]–[8], and Wilke Part II principles for accessible uncertainty visualization [9].

**TABLE I: Models Surveyed vs. Models Run and Selection Rationale**

| Model / Method Family | Status | Hardware / Constraints | Selection Rationale & Key Trade-Off |
| :--- | :--- | :--- | :--- |
| `meta-llama/Llama-3.2-3B-Instruct` | Surveyed (Blocked) | Gated HF; `transformers>=4.43.1` | Approved on HF, but `rope_scaling` failed under course-pinned `transformers==4.38.2`. |
| `microsoft/phi-2` (2.7B) | Surveyed (Not Run) | Ungated; CPU `float32` | Higher CPU latency and noisier label formatting than 1.8B chat-tuned models. |
| LoRA / Fine-Tuned LLMs (7B+) | Surveyed (Not Run) | Requires GPU VRAM | Out of scope under strict CPU-only baseline (`INV-15`); proposed for GPU future work. |
| Fixed-Demo LLM (`Qwen1.5-1.8B-Chat`) [10] | Run (MP 7 / MP 10) | CPU `float32`, 3-token cap | Collapsed on gold (Macro-F1 `0.000`); ~1.1 s/query CPU latency; prompt-slicing & zero-CoT limits. |
| RAG-LLM ($k=10$, `Qwen1.5-1.8B-Chat`) | Run (MP 9 / MP 10) | CPU `float32`, FAISS context | Improved over fixed-demo (`0.123` Macro-F1), but trailed `RAG-KNN` significantly (`H3`, $p_{\text{BH}}=0.0048$). |
| MP 7 Prototype / Majority Baseline | Run (MP 7 / MP 10) | CPU FAISS centroids | Single class centroid underfits multimodal melodic shapes (Acc `0.300`, Macro-F1 `0.241`). |
| **RAG-KNN ($k \in \{3, 5, 10\}$)** | **Run — Selected ($k=5$)** | **CPU FAISS `IndexFlatIP`** | **Highest Macro-F1 (`0.3804` at $k=5$), 3.096 ms CPU latency, zero label hallucination.** |
| Post-Hoc Calibration (Isotonic vs. Temp) [4], [5] | **Run — Temp Selected** | 4-fold stratified OOF | 1-param temp scaling ($T=0.318$) beats isotonic on all 4 metrics without overfitting ~37-item folds. |
| CIS 731 1-D PyTorch `Conv1d` vs. Fixed | Run (MP 9) | CPU PyTorch 2.2.1 | Learned causal kernel (`[0.6774, 0.1100, 0.2046]`) cuts cohort forecast MSE by 17.0%. |

### Data Provenance, Compliance, & Count Reconciliation
Zero prohibited sources (Yelp reviews or SEC filings) are used (`INV-1`). Every artifact traces to an open or research license with verified SHA-256 checksums. Across all text, tables, and manifests, corpus counts reconcile deterministically: **40 CC-BY-4.0 recordings** (58.5 MB, 2,237 A1 notes, 759.46 s) yield **638 base stride-6 chunks** (154 `contour.arch`; split in MP 7 into 32 demonstration + 606 evaluation chunks), **1,076 raw stride-3 expanded silver chunks** (274 `contour.arch`, containing 15 duplicate `chunk_id`s = 1.4%, deduplicated to **1,061 unique serving vectors**), and **50 adjudicated gold chunks** (6 `contour.arch`, 27 clips), totaling **1,126 derived records** (`1,076 + 50`; zero `item_id` overlap).

**TABLE II: Data Provenance, Licensing, and Reconciled Split Governance**

| Source / Artifact | License Class / Whitelist ID | Scale & Reconciled Counts | Ingest Method | Verification & Hygiene Notes |
| :--- | :--- | :--- | :--- | :--- |
| `vocadito` (Zenodo 5578807, v3) [1] | Tier 2 Benchmark / CC-BY-4.0 | 40 clips (58.5 MB); 2,237 notes (759.46 s); 638 stride-6 base chunks | Automated `curl` script to ephemeral Bronze storage | Open CC-BY-4.0; optional lyrics nulled in Scrub; zero Yelp/SEC data |
| `notebooks/gold_adjudicated.jsonl` | Derived (CC-BY-4.0); `source=gold`, `grading_eligible=True` | **50 rows** (12.9 KB) across 27 clips (6 `contour.arch`; 6/8 classes) | MP 9 audio-only human adjudication ($\le 50$ rows, $\le 2\text{ h}$ cap) | SHA-256 `e52b1416b990...`; 0 PII/lyric keys; 0 non-MIDI rows |
| `notebooks/silver_pool_expanded.jsonl` | Derived (CC-BY-4.0); `source=silver`, `grading_eligible=False` | **1,076 raw rows** (335.6 KB; 40 clips; **1,061 unique**; 274 `arch`) | MP 9 stride-3 weak-supervision LF ensemble over A1/A2 CSVs | SHA-256 `c7330ac26061...`; advisory only; 15 duplicates removed at serving |
| `Qwen/Qwen1.5-1.8B-Chat` (HF) [10] | Tongyi Qianwen Research (`tongyi-qianwen-research`) | 1.8B parameters (~3.69 GB safetensors) | `transformers==4.38.2` forced CPU fallback (`torch.float32`) | Local CPU benchmark comparator only; weights untracked in Git |

---

## Methods and Architecture

### End-to-End OSEMN Architecture
1. **Obtain & Scrub (MP 5 / PS 6):** Automated Zenodo download to ephemeral Bronze storage; headerless A1/A2 note CSVs parsed into `(onset, pitch, duration)` with optional lyrics nulled; chunks bounded by $\min(30\text{ s}, 12\text{ notes})$ (mean 12-note window $= 4.07\text{ s}$; stride-6 yields 638 chunks vs. 381 non-overlapping stride-12 chunks, measured inflation $1.67\times$).
2. **Explore & Embed (PS 6 / PS 8):** Each chunk is encoded as a 37-dimensional `float32` L2-normalized vector (`pc12-int25-v1`: 12 pitch-class bins `pc_0..pc_11` + 25 clamped semitone-interval bins `iv_-12..iv_+12`; 148 bytes/vector) indexed in FAISS `IndexIDMap(IndexFlatIP(37))` [2]. Measured native latency: $T_{\text{enc}} = 0.0431\text{ ms}$, $T_{\text{ann}} = 0.0085\text{ ms}$, $k=50$ DTW rescoring $T_{\text{ce}} = 2.4338\text{ ms}$ (total $2.4854\text{ ms}$).
3. **Model & Calibrate (MP 7 / MP 9 / MP 10):** Similarity-weighted `RAG-KNN (k=5)` over leak-free silver chunks (all 50 gold `item_id`s strictly excluded), wrapped in a scikit-learn-compatible estimator and calibrated via 4-fold stratified OOF temperature scaling (mean $T = 0.3182$, fold range `[0.292, 0.371]`) [4]. Few-shot and RAG LLM comparators queried `Qwen/Qwen1.5-1.8B-Chat` via `apply_chat_template` with `temperature=0.0`, `do_sample=False`, and `max_new_tokens=3`¹. For CIS 731 temporal progression analysis, a causal 1-D PyTorch `nn.Conv1d(1, 1, kernel_size=3)` kernel was trained on ordered event-time cohorts `0..7` and evaluated on held-out cohorts `8..9`.
4. **iNterpret, Serve & Monitor (MP 10 / PS 11 / HW 12):** Unified `harness/evaluate.py`, Wilke Part II 5-view HTML dashboard (`notebooks/ps11_dashboard.html`) [9], MLflow Model Registry (`vocadito-contour-rag-knn` v1), VDB serving CLI (`scripts/serve_cli.py`), and PSI/KS drift monitor (`scripts/check_drift.py`).

> **Footnote ¹ (Example Generative AI Classification Prompt — MP 7):** Formatted via `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)` with system role: *"You are an expert music data analyst classifying melodic contours from sequences of MIDI pitches. Classify the sequence into exactly one of: valley, undulating, arch, descending, ascending, mixed, static, undetermined. Output only the exact lowercase label."* Followed by $k$ shuffled `(user: "Sequence: 60 62 64 ...", assistant: "ascending")` demonstration turns and the target query turn `user: "Sequence: <query_notes>"`.

### Fair Experiment Design & Interpretation (Qwen1.5-1.8B-Chat vs. RAG-KNN $k=5$)
Although `RAG-KNN` outperformed `Qwen1.5-1.8B-Chat` significantly on `H3` and `H4`, a rigorous experimental audit shows that the CPU-constrained baseline did **not** give Qwen the same representational or modeling opportunity as `RAG-KNN (k=5)`:

1. **Input Representation Asymmetry:** `RAG-KNN (k=5)` operated directly on pre-computed 37-dim `pc12-int25-v1` pitch-class and semitone-interval histograms, whereas Qwen received raw space-separated MIDI integers as BPE text tokens. Under `max_new_tokens=3` (zero chain-of-thought budget), a 1.8B model had to mentally compute modulo-12 pitch classes, adjacent differences, global peaks/floors, and reversal counts in a single forward pass.
2. **Model-Scale & Environment Pinning Constraint:** Our planned `meta-llama/Llama-3.2-3B-Instruct` comparator failed with a `rope_scaling` `ValueError` under the pinned `transformers==4.38.2` (requiring `>=4.43.1`), forcing fallback to the smaller 1.8B Qwen model in unquantized CPU `float32`.
3. **Retrieval, Prompt-Slicing, & Scoring Asymmetry:** In MP 7, `Fixed-Demo LLM` lacked FAISS semantic retrieval, used random few-shot samples from a 32-chunk pool, and encountered a prompt-slicing mismatch (`generated_text[len(prompt_text):]` applied while `return_full_text=False`), collapsing outputs into the `"mixed"` fallback (`Macro-F1 = 0.016` on MP 7 silver, `0.000` on gold). In MP 9/MP 10, `RAG-LLM` used $k=10$ retrieved contexts (more noise than $k=5$) and emitted degenerate one-hot `1.0` strings rather than calibratable class probabilities.
4. **Protocol for a Fair Head-to-Head Experiment:** To give Qwen equal opportunity against `RAG-KNN (k=5)`: (i) verbalize the exact `pc12-int25-v1` domain features (explicit semitone interval list, pitch range, net displacement, and reversal count) alongside MIDI notes; (ii) supply the identical `k=5` leak-free FAISS neighbors and cosine scores with a unit-tested decoder (verifying no `return_full_text` double-slicing); (iii) score exact sequence log-probabilities $\log P(c \mid x)$ across the 8 valid label tokens so Qwen yields continuous probabilities calibrated via the same 4-fold OOF temperature scaling and evaluated on ECE-10/15, Brier, and NLL; and (iv) on GPU, evaluate LoRA fine-tuning on clip-grouped silver splits to match KNN's 1,061-vector non-parametric memory.
5. **Fair Interpretation:** Accordingly, `H3`/`H4` prove that *under strict CPU-only, zero-finetuning, pinned-dependency constraints*, metric-space retrieval over domain histograms dominates a 1.8B zero/few-shot LLM—not that LLMs are intrinsically unable to classify melodic contour under matched features and fine-tuning.

### Enforced Invariants, Pinned Stack, & CIS 731 Custom Ontology
Formal design-by-contract invariants are enforced in `schema/contracts.py` (`admit_document`, `vdb_upsert` guaranteeing `EmbeddingCompleteness` and `NoOrphanEmbeddings`) and `notebooks/harness/evaluate.py` (`5/5` `pytest` tests passing):

```python
@deal.pre(lambda model, X, y, **kw: len(X) == len(y) and len(y) > 0,
          message="X and y must be non-empty and have equal length.")
@deal.pre(lambda model, X, y, **kw: not (kw.get("source", "gold") == "silver" and kw.get("grading_eligible", True)),
          message="Silver-labeled data must set grading_eligible=False.")
@deal.ensure(lambda _: _check_result_contracts(_.result, len(_.y)),
             message="Output metrics must lie in [0, 1] and confusion matrix must sum to n.")
def evaluate(model, X, y, labels=None, source="gold", grading_eligible=True):
```

**Component Versions & Dependency Discrepancy Log:** Pinned CPU DevContainer (`requirements.lock`, SHA-256 `6e80fc5a0fea...`): `python==3.10.13`, `torch==2.2.1`, `transformers==4.38.2`, `faiss-cpu==1.8.0`, `mlflow==2.11.1`, `pytest==8.1.1`, `deal==4.24.6`, `wheel==0.43.0`, `packaging==23.2`, `scipy==1.15.3`, `scikit-learn==1.7.2`, `pandas==2.3.3`, `numpy==1.26.3`. *Audit Discrepancy:* `.devcontainer/Dockerfile` declares `"jsonschema>=4.26.0"`, whereas the active container environment resolves `jsonschema==4.19.2`; both are documented transparently and frozen verbatim in `requirements.lock` for deterministic reproduction.

**CIS 731 Custom Ontology, Change Log, & Competency Questions:** Derived an 8-class domain ontology (`Corpus`, `Recording`, `Annotation`, `NoteEvent`, `Chunk`, `Embedding`, `ContourLabel`, `License`) with 8 cardinality-constrained relations in `schema/vocadito_chunk.schema.json` (JSON Schema Draft 2020-12, `additionalProperties: false`, conditional `allOf` forcing `n_notes <= 2 -> contour.undetermined`) and `schema/cis731_ontology.md`. *Change Log:* `v1.0` (PS 6: 37-dim vectors, SHA-256 `source_hash`, `contour.*` enum) → `v1.1` (MP 9: audio-only `source=gold` and stride-3 `source=silver`) → `v1.2` (MP 10–HW 12: `grading_eligible` separation, OOF temperature scaling, MIDI-integer sanitization, and 15-duplicate removal). *Verified CQs:* (1) All 40 CC-BY-4.0 recordings yield 154 `contour.arch` chunks in stride-6 (274 in silver, 6 in gold); (2) A1 vs. A2 boundary divergence reflects in gold accuracy (`0.448` A1 vs. `0.286` A2); (3) **0 orphan embeddings** via `vdb_upsert` guards; (4) Partial tail windows (`n_notes < 12`, e.g., `vocadito_1:A1:w0048`) trace cleanly via `derivedFrom`.

---

## Evaluation

### Gold-Standard Report, Agreement, & Solo Validation Fraction
- **Range-Gate Compliance & Solo Validation Fraction:** `notebooks/gold_adjudicated.jsonl` contains exactly **$n = 50$** human-labeled chunks (`source=gold`, `grading_eligible=True`), satisfying the 50–200 HW 12 range gate (`INV-21`) and MP 9 $\le 50$ row cap. Across all 1,126 derived chunks (`50 gold + 1,076 silver`), the solo validation fraction is **$50 / 1,126 = 4.44\%$**—bounded above the $\le 1\%$ large-corpus guideline because the 40-clip Vocadito audio corpus operates at the course's $\ge 1,000$-chunk bounded-audio floor while $n = 50$ sits at the mandatory lower bound of the 50–200 gate.
- **Codebook & Logged Effort:** Annotated strictly audio-only (MIDI hidden to prevent circularity with geometric silver rules) using `notebooks/codebook.md`. Verified effort (`notebooks/attestation.md`): Total Annotated Objects = 50 (PASS), Total Logged Effort = 1,830 s (30.5 min / 0.51 h; gate $\le 7,200\text{ s}$ — PASS), Mean = 36.6 s, Median = 30.0 s, Max = 110.0 s.
- **Intra-Annotator IAA & Silver-to-Gold Agreement:** On the 20-item blind overlap (`notebooks/overlap_ids.txt`), test–retest agreement was 100.0% (`20/20`), Cohen's $\kappa = 1.000$ (95% bootstrap CI `[1.000, 1.000]`; zero discordant pairs yield a degenerate CI reflecting intra-annotator codebook consistency rather than zero population variance). On $n=50$ gold, the weighted LF silver heuristic achieves Accuracy `0.620` (`31/50`) and Macro-F1 `0.591` (95% CI `[0.416, 0.726]`), with top disagreements (`undulating <-> valley`: 4) caused by vocal vibrato inflating reversal counts.

### Headline Metrics, Ablations, & 4-Fold OOF Calibration (Traced to MLflow)
On $n = 50$ adjudicated gold (6 populated classes), `RAG-KNN (k=5)` achieves Accuracy = `0.380` (`0.3800`), Micro-F1 = `0.380`, Macro-F1 = `0.380` (exact `0.3804`; 95% CI `[0.204, 0.517]`), and Weighted-F1 = `0.376`. Four-fold OOF temperature scaling ($T = 0.318$, fold range `[0.292, 0.371]`) cuts 10-bin ECE by **27.7%** (`0.2820 -> 0.2040`), Top-1 Brier by **12.4%** (`0.2601 -> 0.2279`), and Multiclass NLL by **76.4%** (`7.3631 -> 1.7384`) without altering top-1 predictions, outperforming non-parametric isotonic regression across all four metrics (Table III, Fig. 1).

**TABLE III: Classification and 4-Fold OOF Calibration Performance on Adjudicated Gold ($n = 50$, 6 Populated Classes)**

| System / Calibration Variant | Accuracy | Macro-F1 | ECE-10 | ECE-15 | Top-1 Brier | Multiclass NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MP 7 Fixed-Demo LLM (`Qwen1.5-1.8B-Chat`) | 0.000 | 0.000 | — | — | — | — |
| RAG-LLM ($k=10$, `Qwen1.5-1.8B-Chat`) | 0.140 | 0.123 | — | — | — | — |
| MP 7 Prototype / Majority Baseline | 0.300 | 0.241 | — | — | — | — |
| RAG-KNN ($k=10$) | 0.360 | 0.270 | — | — | — | — |
| RAG-KNN ($k=3$) | 0.380 | 0.370 | — | — | — | — |
| RAG-KNN ($k=5$) Uncalibrated (`e8bd79f3`)ᵃ | 0.380 | 0.380 | 0.2820 | 0.2820 | 0.2601 | 7.3631 |
| RAG-KNN ($k=5$) Isotonic (4-Fold OOF) | 0.380 | 0.380 | 0.2101 | 0.2557 | 0.2663 | 2.6071 |
| **RAG-KNN ($k=5$) Temp-Scaled ($T=0.318$, `e8759046`)ᵇ** | **0.380** | **0.380** | **0.2040** | **0.2328** | **0.2279** | **1.7384** |

*ᵃExact Macro-F1 = `0.3804` across all $k=5$ variants (uniform 3-decimal display). ᵇMean 4-fold OOF $T = 0.318$ (range `[0.292, 0.371]`).*

### Pre-Registered Significance Tests (BH FDR, $m = 6$, $B = 10,000$)
Six paired hypotheses were pre-registered before inference on `gold_adjudicated.jsonl` (paired bootstrap $B = 10,000$ [8] with companion exact binomial McNemar test [7] and BH FDR control at $q < 0.05$ [6]; Table IV, Fig. 2).

**TABLE IV: Pre-Registered Paired Comparisons with Benjamini–Hochberg FDR Control ($m = 6$, $B = 10,000$, $n = 50$ Gold)**

| ID | Comparison (A vs. B) | Metric | A | B | $\Delta$ (A − B) [95% CI] | $p_{\text{raw}}$ | $p_{\text{BH}}$ | McNemar $p$ ($n_{10}/n_{01}$) | Sig ($q<0.05$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| H1 | RAG-KNN ($k=5$) vs. Prototype | Macro-F1 | 0.380 | 0.241 | `+0.139 [-0.025, 0.291]` | 0.1088 | 0.1632 | 0.4807 (11/7) | No |
| H2 | RAG-KNN ($k=5$) vs. RAG-KNN ($k=10$) | Macro-F1 | 0.380 | 0.270 | `+0.111 [-0.034, 0.241]` | 0.1836 | 0.2068 | 1.0000 (4/3) | No |
| **H3** | **RAG-KNN ($k=3$) vs. RAG-LLM ($k=10$)** | **Macro-F1** | **0.370** | **0.123** | **`+0.247 [0.078, 0.397]`** | **0.0016** | **0.0048** | **0.0075 (15/3)** | **Yes** |
| **H4** | **RAG-KNN ($k=3$) vs. Fixed-Demo LLM** | **Macro-F1** | **0.370** | **0.000** | **`+0.370 [0.209, 0.508]`** | **`<0.001`ᵃ** | **0.0012** | **`<0.001`ᵃ (19/0)** | **Yes** |
| H5 | RAG-KNN ($k=3$) vs. Prototype | Macro-F1 | 0.370 | 0.241 | `+0.128 [-0.017, 0.263]` | 0.0912 | 0.1632 | 0.4545 (10/6) | No |
| H6 | Uncalibrated vs. Temp-Scaled ($k=5$) | ECE-10 | 0.282 | 0.204 | `+0.078 [-0.033, 0.160]` | 0.2068 | 0.2068 | N/Aᵇ | No |

*ᵃExact H4 values from `notebooks/results.json`: $p_{\text{raw}} = 0.0002$ ($2.00 \times 10^{-4}$), exact binomial McNemar $p = 3.81 \times 10^{-6}$. ᵇMcNemar's test is N/A for H6 because ECE-10 evaluates probabilistic calibration rather than binary correctness.*

### Downsampling Strategy & GPU Execution Impact Analysis
In MP 7, the 638 base stride-6 chunks were partitioned into a 32-chunk stratified demonstration pool (`min(5, len(chunks))` across 7 populated classes) and a **606-chunk evaluation set**. Sweeping $5\text{ shot counts } (k \in \{0, 1, 3, 5, 8\}) \times 5\text{ seeds } (42, 1024, 2048, 4096, 8192) \times 606 = 15,150$ inferences on `Qwen1.5-1.8B-Chat` in CPU `float32` averaged ~1.1 s/inference (~11 min/batch; ~275 min / 4.5 h projected). To complete before the submission window, MP 7 applied unstratified random downsampling (`random.seed(42)`, `random.sample(evaluation_set, k=40)`), reducing execution to **1,000 inferences** ($40 \times 25$, ~43 s/batch, ~18 min; `Macro-F1 = 0.016`, 95% CI `[0.008, 0.025]`). In MP 9/MP 10/HW 12, graded evaluation ran on all $n = 50$ gold chunks without downsampling, while `RAG-LLM` was restricted to a single retrieval depth ($k = 10$) rather than full multi-seed sweeps across $k \in \{3, 5, 10\}$.

**Accounting for Downsampling & GPU Execution:** Moving LLM evaluation from CPU to a dedicated GPU (16–24 GB VRAM, FP16/BF16 with batched KV caching) yields a ~30×–100× throughput gain, compressing 15,150 inferences from ~4.5 h to under 10 min and requiring four explicit methodological adjustments:
1. **Eliminating Unstratified Downsampling Bias:** Unstratified $n = 40$ subsampling risks dropping minority classes (`static`, `mixed`) and inflating CI width. GPU throughput eliminates downsampling on `vocadito` ($n = 606$ base / $1,061$ deduplicated silver) and enables full 5-seed sweeps across $k \in \{3, 5, 10\}$; if downsampling is ever needed for 7B–70B models, it must use **clip-grouped stratified sampling** to preserve minority classes and prevent same-clip leakage.
2. **Floating-Point Precision & Kernel Non-Determinism:** Switching from CPU `float32` to GPU `float16`/`bfloat16` or 4-bit/8-bit quantization introduces numerical drift and non-deterministic cuBLAS/FlashAttention reductions; experiments must enable `torch.use_deterministic_algorithms(True)`, pin seeds, and verify metric stability (`tol=1e-3`) against the CPU baseline (`INV-15`).
3. **Batched Left-Padding Integrity:** Causal-LM GPU batching requires left-padding with explicit `attention_mask` tensors; incorrect right-padding silently corrupts token positions and depresses classification accuracy.
4. **Dependency Parity & Serving Cost:** Running `Llama-3.2-3B-Instruct` or Qwen2.5 on GPU requires upgrading `transformers>=4.43.1` inside a conditional GPU/CPU digest-pinned image (`INV-14`), and production trade-offs must still account for GPU memory/latency overhead (~20–80 ms/query vs. 3.096 ms CPU FAISS `RAG-KNN`).

### Small-$n$ Statistical Power Limits & Zero-Support Classes
- **Small-$n$ Power Ceiling (Large vs. Moderate Effects):** On the advisory leave-one-out silver power curve (`grading_eligible=False`, Fig. 3), $n = 50$ yields a 95% bootstrap CI width of **0.254** for Macro-F1 (`0.2542`) and **0.280** for Accuracy—narrowing ~4× to **0.064** / **0.060** at $n = 1,000$. Consequently, at $n = 50$, the minimum detectable effect size after BH FDR control ($m = 6$) is approximately $\Delta \approx 0.20\text{--}0.25$: only large effects (`H3`: $+0.247$; `H4`: $+0.370$) reach significance, whereas moderate gains (`H1`: $+0.139$, `H2`: $+0.111$, `H5`: $+0.128$, `H6`: $+0.078$ ECE-10) are statistically underpowered rather than proven null. Resolving moderate improvements of $\Delta \approx 0.10\text{--}0.14$ requires expanding adjudicated gold to **$n = 250\text{--}500$** chunks (where CI width falls to `~0.09–0.14`). Small $n = 50$ also limits 4-fold OOF calibration to ~37–38 training examples per fold, directly explaining why 1-parameter temperature scaling outperforms non-parametric isotonic regression.
- **Zero-Support Classes (`static` and `undetermined`):** Both classes have **0/50 (0.0%)** gold support (`static`: 4/1,076 = 0.4% silver; `undetermined`: 0/1,076 = 0.0% silver) because `vocadito` comprises unaccompanied melodic singing phrases with $\ge 3$ notes and pitch variation exceeding the $\le 2$-semitone `static` threshold. Statistically, Macro-F1 is computed as the unweighted mean strictly over the **6 populated classes**; however, any single false positive predicted into a zero-support class appends a `0.000` F1 entry to the denominator (depressing Macro-F1 by $1/7 \approx 14.3\%$). Furthermore, because `undetermined` doubles as the safety-trap fallback in `parse_constrained_label`, its recall cannot be audited on current gold without targeted expansion (explicitly sampling the 4 silver `static` chunks, $<3$-note tail windows, and low-SNR/unvoiced probes).

### Cohort Stratification, CIS 731 Convolution, & Error Analysis
- **Event-Time Cohort Stratification:** Early ($t=0\text{--}2$, $n=18$: Acc `0.500`, Macro-F1 `0.535`), Mid ($t=3\text{--}5$, $n=20$: Acc `0.300`, Macro-F1 `0.321`), and Late ($t=6\text{--}9$, $n=12$: Acc `0.333`, Macro-F1 `0.303`). Accuracy disparity across phrase strata is non-significant: **$\chi^2(2, n = 50) = 1.754, p = 0.416$**.
- **CIS 731 Learned 1-D PyTorch Conv Kernel:** Across 10 ordered silver cohorts, `valley` exhibits one significant transition (Cohort 5→6, drift `-0.143`, 95% CI `[-0.262, -0.029]`). On held-out cohorts `8..9`, the learned causal kernel (`[0.6774, 0.1100, 0.2046]`) outperforms the fixed `[0.25, 0.50, 0.25]` smoothing kernel (`MSE = 0.003069` vs. `0.003699`, **−17.0% MSE**; `MAE = 0.0352` vs. `0.0375`).
- **Global & Local Error Analysis (`31/50` Misclassifications):** Global permutation importance (50 CPU repeats, Fig. 4) shows **8 of top 10 features are absolute pitch classes (`pc_*`)**, led by `pc_1 = 0.134 ± 0.037` ($\pm 1\text{ SD}$), confirming a singer key/register shortcut over relative intervals (`iv_*`, 2/10). Local inspection (`error_analysis_misclassifications.csv`) reveals **31/31 (100.0%)** misclassifications retrieve $\ge 1$ same-clip neighbor (cosine `0.85–0.98`), `valley` absorbs `23/50` gold predictions (`17` false positives), `11/31` errors occurred at confidence $\ge 0.60$, `12/31` assigned `0.000` true-class probability, and `15` duplicate `chunk_id`s in raw silver double-weighted votes prior to HW 12 deduplication.

---

## Ethics, Limitations, and Reflection

### PS 11 Findings & Implemented Mitigations
1. **Privacy, Voiceprints, & No-Lyric Reproduction:** Static VDB corpus (no live broadcast or caller PII); raw `.wav` vocal biometrics are mitigated via pseudonymized IDs (`vocadito_1..40`), ephemeral local Bronze storage excluded from Git, nulled optional lyrics, and `scripts/verify_pipeline.py` enforcing 0/1,126 PII/lyric keys and 0/1,126 non-MIDI rows.
2. **Prompt Injection & Label Hallucination:** Mitigated by defaulting serving to calibrated `RAG-KNN (k=5)` ($T = 0.3182$), enforcing `sanitize_midi_sequence` (strict `[0, 127]` integer validation) in `scripts/serve_cli.py`, and trapping out-of-schema LLM strings to `undetermined` via `parse_constrained_label`.
3. **Representational Harm, Leakage, & Ecological Fallacy:** Early/Mid/Late strata reflect phrase position within clips, never singer/listener demographics. Survivorship bias (`static`/`undetermined` zero gold support) and A1 vs. A2 annotator disparity (`0.448` vs. `0.286`) are surfaced in the PS 11 dashboard Limitations Panel (`notebooks/ps11_dashboard.html`), while all 15 duplicate silver `chunk_id`s are removed from the registered/served index (`1,061` unique vectors) and `grading_eligible=False` is enforced on all silver evaluations.

### Reflection: Hardest Invariants & Priorities for Future Work
- **Hardest Technical Challenge & Invariants:** Maintaining strict environment/dependency compatibility on the pinned CPU DevContainer (resolving `mlflow==2.11.1`'s `packaging<24` conflict, isolating AMD/CUDA fallback, fixing `devcontainer.json` `${localEnv}` colon truncation on `@sha256:` digests, and logging `jsonschema` 4.19.2 vs. `>=4.26.0`) while enforcing zero-leakage evaluation separation (`grading_eligible=False` and discovering same-clip stride-3 neighbor leakage).
- **Key Learning:** Empirical interpretability (permutation importance + local neighbor audits) and statistical power curves (`n=50` CI width `0.254`) expose structural shortcuts (`pc_1`) and sampling floors that aggregate point metrics conceal.
- **Top Priorities for Future Work:** (1) Replace the 37-dim absolute pitch-class histogram with a transposition-invariant interval-sequence representation; (2) enforce clip-grouped index/validation splits to eliminate 100% same-clip leakage; (3) expand multi-rater adjudicated gold to $n = 250\text{--}500$ with targeted sampling of `static` and `undetermined` cases; and (4) run the fair GPU head-to-head comparison against `Qwen` / `Llama-3.2` with matched interval features and log-probability calibration.

---

## Reproducibility, MLOps, and Serving

### Digest-Pinned Environment & `make verify` Results
Base image pinned by immutable SHA-256 digest (`pytorch/pytorch@sha256:11691e035a3651d25a87116b4f6adc113a27a29d8f5a6a583f8569e0ee5ff897`) in `.devcontainer/Dockerfile` and `.devcontainer/devcontainer.json`, paired with `requirements.lock` (SHA-256 `6e80fc5a0fea...`) and GitHub Actions CI (`.github/workflows/verify.yml`). Running `make verify` (`reproduce.md`) passes all four CPU gates deterministically: (1) Dockerfile `@sha256:` digest & lockfile SHA-256 verified; (2) gold $n=50 \in [50, 200]$, silver $n=1,076 \ge 1,000$, CIS 731 schema/ontology present, 0 PII/lyrics; (3) `pytest -q tests/test_harness.py` **5 passed** (`0.98 s`); (4) CPU headline reproduction (`tol=1e-3`): Acc `0.3800`, Macro-F1 `0.3804`, uncalibrated ECE-10 `0.2820`, temp-scaled ECE-10 `0.2040`.

### MLflow Lineage, VDB Serving CLI, & PSI/KS Drift Monitoring
- **MLflow Lineage & Registry (`make mlflow-log`):** Experiment `cis731-vocadito-hw12` logs runs `e8bd79f3` (uncalibrated) and `e8759046` (temp-scaled) with `git_sha=4dcdabbaab53`, data/lockfile/Dockerfile SHA-256 tags, and registers **`vocadito-contour-rag-knn` v1** (`Stage=Production`, `Alias=champion`, 1,061 deduplicated vectors, $T=0.3182$; reload smoke on `vocadito_39:A1:w0000` → `descending`, `conf=0.7679`), exported to `mlflow_export/runs_summary.{json,csv}`.
- **VDB Serving CLI (`make serve-smoke`):** `scripts/serve_cli.py --smoke-test` passes on CPU (`artifacts/serve_smoke_report.json`): 1,061 unique vectors, **3.096 ms** latency, `vocadito_39:A1:w0000` → `descending` (`conf=0.7679`), `prompt_injection_blocked=True`, `out_of_range_midi_blocked=True`.
- **PSI / KS Drift Monitoring (`make drift-check`):** `scripts/check_drift.py` (`drift_runbook.md`) monitors all 37 features (Warning: $0.10 \le \text{PSI} < 0.25$ or KS $p < 0.05$; Critical: $\text{PSI} \ge 0.25$ or Bonferroni KS $p < 0.00135 = 0.05/37$; Table V).

**TABLE V: 37-Feature Population Stability Index (PSI) and Two-Sample KS Drift Audit (`artifacts/drift_report.json`)**

| Distribution Comparison | $n_{\text{ref}} / n_{\text{cur}}$ | Status | Max PSI (Top Feature) | Alerts (Warn / Crit) |
| :--- | :---: | :---: | :---: | :---: |
| Silver Pool (Ref) vs. Adjudicated Gold (Cur) | 1,076 / 50 | **CRITICAL** | `0.5943` (`pc_10`) | 13 / 5 |
| Silver Early Cohort ($t=0\text{--}2$) vs. Late Cohort ($t=6\text{--}9$) | 465 / 262 | **CRITICAL** | `0.3795` (`iv_-5`) | 10 / 7 |
| Synthetic Positive Control: Gold vs. $+2$-Semitone Transposed Gold | 50 / 50 | **CRITICAL** | `1.3397` (`pc_7`) | 2 / 8 |

---

## GenAI Audit
Yes — the Generative AI Kit (v3.3) was used under the "Grammarly on Steroids" policy across HW 12 and post-presentation revisions to audit integration artifacts, scaffold verification/MLflow/serving/drift scripts (`scripts/verify_pipeline.py`, `Makefile`, `reproduce.md`, `.github/workflows/verify.yml`, `scripts/log_mlflow_run.py`, `scripts/serve_cli.py`, `scripts/check_drift.py`, `drift_runbook.md`), and structure this technical report strictly from verified local files (`results.json`, `mlflow_export/runs_summary.json`, `artifacts/serve_smoke_report.json`, `artifacts/drift_report.json`, `attestation.md`, and upstream PS 6 / MP 7 / MP 9 / MP 10 / PS 11 logs). All code execution, digest pinning, human gold annotations (`source=gold`), and metric verifications were performed locally by the author. Complete assistance transcripts are submitted in `GenAI.pdf`.

---

## References (IEEE Format)
[1] R. M. Bittner, K. Pasalo, J. J. Bosch, G. Meseguer-Brocal, and D. Rubinstein, "vocadito: A dataset of solo vocals with f0, note, and lyric annotations," *Zenodo*, record 5578807, v3, 2021, doi: 10.5281/zenodo.5578807.  
[2] M. Douze et al., "The Faiss library," *arXiv preprint arXiv:2401.08281*, 2024.  
[3] P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 9459–9474, 2020.  
[4] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, PMLR, vol. 70, pp. 1321–1330, 2017.  
[5] B. Zadrozny and C. Elkan, "Transforming classifier scores into accurate multiclass probability estimates," in *Proc. 8th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, pp. 694–699, 2002.  
[6] Y. Benjamini and Y. Hochberg, "Controlling the false discovery rate: A practical and powerful approach to multiple testing," *J. Royal Statistical Society: Series B*, vol. 57, no. 1, pp. 289–300, 1995.  
[7] Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.  
[8] G. James, D. Witten, T. Hastie, R. Tibshirani, and J. Taylor, *An Introduction to Statistical Learning with Applications in Python*. Cham, Switzerland: Springer, 2023.  
[9] C. O. Wilke, *Fundamentals of Data Visualization: A Primer on Making Informative and Compelling Figures*. Sebastopol, CA, USA: O'Reilly Media, 2019.  
[10] J. Bai et al., "Qwen technical report," *arXiv preprint arXiv:2309.16609*, 2023 (model evaluated: `Qwen/Qwen1.5-1.8B-Chat`).
