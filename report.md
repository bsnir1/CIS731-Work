# CIS 731 Final Project Technical Report: Reproducible Melodic-Contour Classification and Retrieval on Vocadito

**Author:** Barak Snir (Team 2 — Solo CIS 731)  
**Taxonomy Coordinates (3x5x5):** Predictive Analytics | Multimedia (Audio) | VDB Track (Locked at PS 4)  
**Git Tag & Commit:** `hw12-final` (verified at `4dcdabbaab53`)  
**Environment:** Digest-Pinned CPU DevContainer (`pytorch/pytorch@sha256:11691e035a3651d25a87116b4f6adc113a27a29d8f5a6a583f8569e0ee5ff897`)

---

## Problem, Data, and Provenance

### Abstract & Problem Statement
Monophonic singing-voice analysis requires mapping short vocal phrases into interpretable melodic-contour classes without relying on copyrighted lyrics or GPU-only large language models. This project implements an end-to-end, reproducible OSEMN vector-database (VDB) pipeline over the **vocadito** solo singing corpus (Zenodo record `5578807`, v3) to classify 12-note melodic windows into eight locked contour classes (`valley`, `undulating`, `arch`, `descending`, `ascending`, `mixed`, `static`, `undetermined`). Across PS 4 through HW 12, we compare fixed-demonstration few-shot LLMs (`Qwen/Qwen1.5-1.8B-Chat`), retrieval-augmented LLMs, and metric-space `RAG-KNN` over 37-dimensional L2-normalized pitch-class and interval histograms, enforcing formal `deal` contracts, post-hoc calibration, Benjamini-Hochberg multiple-testing control, ethics guardrails, MLflow lineage tracking, and PSI/KS drift monitoring on a strict CPU baseline.

### Track & Related Work
The project is locked to the **VDB Track** (established at PS 4; no live ASR broadcast capture). Our design draws on FAISS exact inner-product search (`IndexFlatIP` wrapped in `IndexIDMap` for cosine equivalence on unit vectors; Douze et al., arXiv:2401.08281), retrieval-augmented classification (Lewis et al.), statistical resampling and Benjamini-Hochberg FDR control (ISLP Chs. 5 & 13), post-hoc temperature scaling for top-label calibration, and Wilke Part II principles for accessible uncertainty visualization.

### Data Provenance & Compliance
Zero prohibited sources (Yelp reviews or SEC filings) are used. Every artifact traces to an open or research license with verified SHA-256 checksums:

| Source / Artifact | License Class / Whitelist ID | Scale & Coverage | Ingest Method | Verification & Hygiene Notes |
| :--- | :--- | :--- | :--- | :--- |
| `vocadito` (Zenodo `5578807`, v3, 2021) | Tier 2 Benchmark / `CC-BY-4.0` | 40 solo vocal clips (58.5 MB); 2,237 notes (759.46 s); 638 stride-6 base chunks | Automated `curl` script to ephemeral Bronze storage | Open `CC-BY-4.0` corpus; optional lyrics nulled during Scrub; zero Yelp/SEC data |
| `notebooks/gold_adjudicated.jsonl` | Derived (`CC-BY-4.0`); `source=gold`, `grading_eligible=True` | 50 rows (12.9 KB) across 27 clips | MP 9 audio-only human adjudication (`<=50` rows, `<=2h` cap) | SHA-256 `e52b1416b990...`; 0 PII/lyric keys; 0 non-MIDI rows |
| `notebooks/silver_pool_expanded.jsonl` | Derived (`CC-BY-4.0`); `source=silver`, `grading_eligible=False` | 1,076 rows (335.6 KB) across 40 clips (`1,061` unique after dedup) | MP 9 stride-3 weak-supervision LF ensemble over A1/A2 note CSVs | SHA-256 `c7330ac26061...`; advisory only; 15 duplicate `chunk_id`s removed at serving |
| `Qwen/Qwen1.5-1.8B-Chat` (Hugging Face) | Tongyi Qianwen Research License (`tongyi-qianwen-research`) | 1.8B parameters (~3.69 GB safetensors) | `transformers==4.38.2` forced CPU fallback | Local CPU benchmark comparator only; weights untracked in Git |

---

## Methods and Architecture

### End-to-End OSEMN Architecture
1. **Obtain & Scrub (MP 5 / PS 6):** Automated Zenodo download to ephemeral Bronze storage; headerless A1/A2 note CSVs parsed into `onset`, `pitch`, `duration`; optional lyrics excluded; chunks bounded by `min(30 s, 12 notes)` (average 12-note window = `4.07 s` across 2,237 notes; stride-6 yields 638 chunks vs. 381 non-overlapping stride-12 chunks, measured inflation `1.67x` vs. theoretical `2.0x`).
2. **Explore & Embed (PS 6 / PS 8):** Each chunk is encoded as a 37-dimensional `float32` L2-normalized vector (`pc12-int25-v1`: 12 pitch-class bins `pc_0..pc_11` + 25 clamped semitone-interval bins `iv_-12..iv_+12`; 148 bytes/vector) indexed in FAISS `IndexIDMap(IndexFlatIP(37))`. Measured native query latency: `T_enc = 0.0431 ms`, `T_ann = 0.0085 ms`, `k=50` DTW rescoring `T_ce = 2.4338 ms` (total `2.4854 ms`).
3. **Model & Calibrate (MP 7 / MP 9 / MP 10):** Similarity-weighted `RAG-KNN (k=5)` over leak-free silver chunks (all 50 gold `item_id`s strictly excluded), wrapped in a scikit-learn-compatible estimator and calibrated via 4-fold stratified out-of-fold temperature scaling (mean `T = 0.3182`, fold range `[0.292, 0.371]`). For temporal progression analysis (CIS 731), a causal 1-D PyTorch `nn.Conv1d(1, 1, kernel_size=3)` kernel was trained on ordered event-time cohorts `0..7` and evaluated on held-out cohorts `8..9`.
4. **iNterpret, Serve & Monitor (MP 10 / PS 11 / HW 12):** Unified `harness/evaluate.py`, Wilke Part II 5-view HTML dashboard (`notebooks/ps11_dashboard.html`), MLflow Model Registry (`vocadito-contour-rag-knn` v1), VDB serving CLI (`scripts/serve_cli.py`), and PSI/KS drift monitor (`scripts/check_drift.py`).

### Enforced Invariants & `deal` Contract Excerpts
Formal design-by-contract invariants are enforced in `schema/contracts.py` (`admit_document`, `vdb_upsert` guaranteeing `EmbeddingCompleteness` and `NoOrphanEmbeddings`) and `notebooks/harness/evaluate.py` (all **5/5 `pytest` tests passing**):

```python
@deal.pre(lambda model, X, y, **kw: len(X) == len(y) and len(y) > 0,
          message="X and y must be non-empty and have equal length.")
@deal.pre(lambda model, X, y, **kw: not (kw.get("source", "gold") == "silver" and kw.get("grading_eligible", True)),
          message="Silver-labeled data must set grading_eligible=False.")
@deal.ensure(lambda _: _check_result_contracts(_.result, len(_.y)),
             message="Output metrics must lie in [0, 1] and confusion matrix must sum to n.")
def evaluate(model, X, y, labels=None, source="gold", grading_eligible=True): ...
```

### Component Versions & Integration Discrepancy Log
Pinned CPU DevContainer (`requirements.lock`, SHA-256 `6e80fc5a0fea...`): `python==3.10.13`, `torch==2.2.1`, `transformers==4.38.2`, `faiss-cpu==1.8.0`, `mlflow==2.11.1`, `pytest==8.1.1`, `deal==4.24.6`, `wheel==0.43.0`, `packaging==23.2`, `scipy==1.15.3`, `scikit-learn==1.7.2`, `pandas==2.3.3`, `numpy==1.26.3`.  
*Integration Audit Discrepancy:* `.devcontainer/Dockerfile` declares `"jsonschema>=4.26.0"`, whereas the active container environment resolves `jsonschema==4.19.2`. Both are documented and frozen verbatim in `requirements.lock` for deterministic reproduction.

### CIS 731 Custom Ontology, Change Log, & Competency-Question Results
Rather than reusing the instructor's trope schema, we derived an 8-class domain ontology (`Corpus`, `Recording`, `Annotation`, `NoteEvent`, `Chunk`, `Embedding`, `ContourLabel`, `License`) with 8 typed cardinality-constrained relations in `schema/vocadito_chunk.schema.json` (JSON Schema Draft 2020-12, `additionalProperties: false`, conditional `allOf` forcing `n_notes <= 2 -> contour.undetermined`, verified with `rfc3339-validator`) and `schema/cis731_ontology.md`:
* **Change Log:** `v1.0` (PS 6: extended MP 5 `TranscriptChunk` with 37-dim vectors, SHA-256 `source_hash`, and `contour.*` enum) -> `v1.1` (MP 9: added audio-only `source=gold` and stride-3 `source=silver` expansion) -> `v1.2` (MP 10–HW 12: added `grading_eligible` separation, OOF temperature scaling, and MIDI-integer sanitization).
* **Competency Questions Verified:** (1) All 40 `CC-BY-4.0` recordings yield 154 `contour.arch` chunks in stride-6 (274 in silver, 6 in gold); (2) A1 vs. A2 cross-annotator boundary queries surface segmentation divergence reflected in gold accuracy (`0.4483` on A1 vs. `0.2857` on A2); (3) **0 orphan embeddings** exist due to `vdb_upsert` admission guards and 1-to-1 `ID_MAP` tracking; (4) Partial tail windows (`n_notes < 12`, e.g., `vocadito_1:A1:w0048` with `n_notes=11`) trace cleanly to source annotations via `derivedFrom`.

---

## Evaluation

### Gold-Standard Report & Agreement Evidence
* **Range-Gate Compliance:** `notebooks/gold_adjudicated.jsonl` contains exactly **`n = 50`** human-labeled chunks (`source=gold`, `grading_eligible=True`), satisfying the 50–200 HW 12 range gate and the `<=50` MP 9 row cap.
* **Codebook & Effort:** Annotated audio-only (MIDI hidden to prevent circularity with geometric silver rules) using the 8 perceptual contour definitions and explicit tie-breaking precedence in `notebooks/codebook.md`. Effort (`notebooks/attestation.md`): Total Annotated Objects:** 50 (Gate: <= 50 objects — **PASS**) | Total Logged Effort:** 1830 seconds (30.5 minutes / 0.51 hours; Gate: <= 7,200s / 2.0 hours — **PASS**) | Per-Item Effort Summary:** Mean = 36.6s | Median = 30.0s | Max = 110s
* **Solo Intra-Annotator Agreement (Test-Retest):** On the 20-item blind overlap (`notebooks/overlap_ids.txt`) re-labeled after a multi-hour washout break, agreement was **100.0% (20/20)** with **Cohen's kappa = 1.000 (95% bootstrap CI `[1.000, 1.000]`, 0 disagreements)**. As a solo CIS 731 team, this documents codebook consistency while keeping held-out gold validation strictly separated from the 1,076-chunk silver index (zero `item_id` overlap).
* **Weak-Supervision Agreement (Silver vs. Gold):** On `n = 50` gold, the weighted LF silver heuristic achieves Accuracy `0.620` and Macro-F1 `0.591` (95% CI `[0.416, 0.726]`). Top disagreement pairs (`undulating -> valley`: 4; `ascending -> undulating`: 3; `arch -> undulating`: 3) stem from vocal vibrato inflating direction-reversal counts.

### Headline Metrics, Ablations, & Calibration (Traced to MLflow)
On `n = 50` adjudicated gold (6 populated classes; `static` and `undetermined` have 0 gold support), `RAG-KNN (k=5)` achieves **Accuracy = `0.3800`**, **Micro-F1 = `0.3800`**, **Macro-F1 = `0.3804`** (`0.382` in MP 9 tie-breaking; 95% CI `[0.204, 0.517]`), and **Weighted-F1 = `0.3755`**.

| System / Calibration Variant | Accuracy | Macro-F1 | ECE (10-bin) | ECE (15-bin) | Top-1 Brier | Multiclass NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MP 7 Fixed-Demo LLM (`Qwen1.5-1.8B-Chat`) | 0.000 | 0.000 | — | — | — | — |
| RAG-LLM (`k=10`, `Qwen1.5-1.8B-Chat`) | 0.140 | 0.123 | — | — | — | — |
| MP 7 Prototype / Majority Baseline | 0.300 | 0.241 | — | — | — | — |
| RAG-KNN (`k=10`) | 0.360 | 0.270 | — | — | — | — |
| RAG-KNN (`k=3`) | 0.380 | 0.370 | — | — | — | — |
| RAG-KNN (`k=5`) Uncalibrated (`e8bd79f3`) | 0.380 | 0.380 | 0.2820 | 0.2820 | 0.2601 | 7.3631 |
| RAG-KNN (`k=5`) Isotonic (4-fold OOF) | 0.380 | 0.380 | 0.2101 | 0.2557 | 0.2663 | 2.6071 |
| **RAG-KNN (`k=5`) Temp-Scaled (`T=0.318`, `e8759046`)** | **0.380** | **0.380** | **0.2040** | **0.2328** | **0.2279** | **1.7384** |

4-fold out-of-fold temperature scaling cuts 10-bin ECE by **27.7%** (`0.2820 -> 0.2040`), Top-1 Brier by **12.4%**, and NLL by **76.4%** (`7.3631 -> 1.7384`) without degrading classification accuracy, outperforming non-parametric isotonic regression which overfits small fold counts (`n ~ 37`).

### Pre-Registered Significance Tests (Benjamini-Hochberg FDR, `m = 6`, `B = 10,000`)
Six paired hypotheses were pre-registered before inference on `gold_adjudicated.jsonl` (paired bootstrap `B = 10,000` with companion exact McNemar test; BH FDR at `q = 0.05`):

| ID | Comparison | Metric | A | B | Diff (95% CI) | `p_raw` | `p_BH` | McNemar `p` | Sig (`q<0.05`) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| H1 | RAG-KNN (`k=5`) vs. MP 7 Prototype | Macro-F1 | 0.380 | 0.241 | `+0.139 [-0.025, 0.291]` | 0.1088 | 0.1632 | 0.4807 | False |
| H2 | RAG-KNN (`k=5`) vs. RAG-KNN (`k=10`) | Macro-F1 | 0.380 | 0.270 | `+0.111 [-0.034, 0.241]` | 0.1836 | 0.2068 | 1.0000 | False |
| **H3** | **RAG-KNN (`k=3`) vs. RAG-LLM (`k=10`)** | **Macro-F1** | **0.370** | **0.123** | **`+0.247 [0.078, 0.397]`** | **0.0016** | **0.0048** | **0.0075** | **True** |
| **H4** | **RAG-KNN (`k=3`) vs. MP 7 Fixed-Demo LLM** | **Macro-F1** | **0.370** | **0.000** | **`+0.370 [0.209, 0.508]`** | **0.0002** | **0.0012** | **0.0000** | **True** |
| H5 | RAG-KNN (`k=3`) vs. MP 7 Prototype | Macro-F1 | 0.370 | 0.241 | `+0.128 [-0.017, 0.263]` | 0.0912 | 0.1632 | 0.4545 | False |
| H6 | Uncalibrated vs. Temp-Scaled (`k=5`) | ECE-10 | 0.282 | 0.204 | `+0.078 [-0.033, 0.160]` | 0.2068 | 0.2068 | N/A | False |

*Small-n Power Limit (Silver Advisory, `grading_eligible=False`):* Subsampling leave-one-out silver predictions shows 95% Macro-F1 CI width is **`0.2542`** at `n = 50` (narrowing 4x to `0.0638` at `n = 1,000`), explaining why only large effects (`H3`, `H4`; `delta >= +0.247`) survive BH FDR control while moderate gains (`+0.08` to `+0.14`) cannot reach significance at `n = 50`.

### Cohort Stratification, CIS 731 Convolution, & Error Analysis
* **Event-Time Cohort Stratification:** Stratifying gold by phrase progression yields Early (`t=0..2`, `n=18`: Acc `0.5000`, Macro-F1 `0.5354`), Mid (`t=3..5`, `n=20`: Acc `0.3000`, Macro-F1 `0.3207`), and Late (`t=6..9`, `n=12`: Acc `0.3333`, Macro-F1 `0.3028`); accuracy disparity is non-significant (`chi2 = 1.7544`, `p = 0.4159`).
* **CIS 731 Learned 1-D PyTorch Conv Kernel:** Across 10 ordered silver cohorts, `valley` shows one significant transition (`Cohort 5->6`, drift `-0.143`, 95% CI `[-0.262, -0.029]`). On held-out cohorts `8..9`, the learned causal 1-D PyTorch kernel (`[0.6774, 0.1100, 0.2046]`) outperforms the fixed `[0.25, 0.50, 0.25]` smoothing kernel (`MSE = 0.003069` vs. `0.003699`; `MAE = 0.0352` vs. `0.0375`).
* **Global & Local Error Analysis (31/50 Misclassifications):** Global permutation importance (50 CPU repeats) reveals that **8 of the top 10 features are absolute pitch classes** (`pc_*`, led by `pc_1 = +0.1341 +/- 0.0369`), proving the 37-dim histogram relies on key/register shortcuts rather than transposition-invariant intervals (`iv_-4 = -0.0462`). Local inspection (`error_analysis_misclassifications.csv`) shows **31/31 (100%)** misclassifications retrieve at least one same-clip neighbor (cosine `0.85–0.98`), `valley` absorbs **23/50** gold predictions (17 false positives), and 15 duplicate `chunk_id`s in raw `silver_pool_expanded.jsonl` double-weighted neighbor votes.

---

## Ethics, Limitations, and Reflection

### PS 11 Findings & Implemented Mitigations
1. **Privacy & No-Lyric-Reproduction:** Because the VDB track ingests a static research corpus rather than live call-in speech, caller PII does not apply; however, raw `.wav` files carry singer vocal biometrics (voiceprints) and potential lyric copyright exposure. *Implemented:* Singers remain pseudonymized (`vocadito_1..40`), optional lyrics are nulled during Scrub, raw `.wav` files are excluded from Git in ephemeral storage, and `scripts/verify_pipeline.py` enforces 0 flagged PII/lyric keys and 0 non-MIDI-integer tokens across all 1,126 records.
2. **Prompt Injection & Label Hallucination:** Free-text metadata concatenated into LLM prompts creates an injection surface, and `Qwen1.5-1.8B-Chat` collapsed on fixed-demo (`Macro-F1 = 0.000`). *Implemented:* Defaulted production serving to metric-space `RAG-KNN (k=5)` with temperature scaling (`T = 0.3182`), enforced `sanitize_midi_sequence` (strict `[0, 127]` integer validation) in `scripts/serve_cli.py`, and trapped out-of-schema LLM strings to `undetermined`.
3. **Representational Harm, Leakage, & Ecological Fallacy:** Event-time strata (`Early/Mid/Late`) track phrase position within recordings, never singer or listener demographics. Survivorship bias leaves `static` and `undetermined` with 0 gold support, and `A1` (`0.4483`) outperforms `A2` (`0.2857`). *Implemented:* Deduplicated all 15 duplicate silver `chunk_id`s in the MLflow-registered and CLI-served FAISS index (`1,061` unique vectors), enforced `grading_eligible=False` on all silver evaluations, and surfaced every bias and CI bound in the PS 11 dashboard Limitations Panel (`notebooks/ps11_dashboard.html`).

### Reflection: Hardest Invariants & What We Would Change
* **Hardest Technical Challenge & Invariants:** Maintaining strict environment/dependency compatibility on the pinned CPU DevContainer (resolving `mlflow==2.11.1`'s `packaging<24` conflict against `wheel` and `pytest` without breaking container builds) and enforcing true evaluation separation (`grading_eligible=False` on silver alongside zero-leakage retrieval—even after removing exact gold `item_id`s, adjacent stride-3 windows from the same clip still leaked into top-5 neighbors).
* **Key Learning:** Empirical interpretability (permutation importance + local neighbor audits) and statistical power curves (`n=50` CI width `0.254`) expose failure modes that aggregate accuracy hides—showing that a 37-dim histogram was exploiting singer key (`pc_1`) rather than pure melodic contour.
* **Top Priority for Future Work:** Replace the 37-dim absolute pitch-class histogram with a transposition-invariant interval-sequence representation (e.g., ordered interval n-grams or DTW/1-D CNN embeddings), enforce **clip-level** train/index/gold splits so no same-clip neighbor can enter FAISS, and expand multi-rater human gold labels from `n = 50` toward `n >= 200` to detect moderate (`~0.10`) Macro-F1 gains.

---

## Reproducibility, MLOps, and Serving

### Digest-Pinned Environment & `make verify` Results
The base image is pinned by immutable SHA-256 digest (`pytorch/pytorch@sha256:11691e035a3651d25a87116b4f6adc113a27a29d8f5a6a583f8569e0ee5ff897`) in `.devcontainer/Dockerfile` and `.devcontainer/devcontainer.json`, paired with `requirements.lock` (SHA-256 `6e80fc5a0fea...`) and GitHub Actions CI (`.github/workflows/verify.yml`). Running `make verify` on the CPU baseline (`reproduce.md`) passes all four gates deterministically:
1. **Environment Pins:** Dockerfile `@sha256:` digest verified; `requirements.lock` checksum matched (`6e80fc5a0fea...`).
2. **Gold Range & Hygiene Gate:** `gold n = 50` (within `[50, 200]`), `silver n = 1,076` (`>= 1,000`), CIS 731 schema/ontology files present, zero PII/lyric tokens.
3. **Contract Tests:** `pytest -q tests/test_harness.py` — **5 passed** (`0.98 s`).
4. **CPU Headline Reproduction (`tol = 1e-3`):** Reproduced Accuracy `0.3800`, Macro-F1 `0.3804`, uncalibrated ECE-10 `0.2820`, and 4-fold OOF temp-scaled ECE-10 `0.2040` against `notebooks/results.json`.

### MLflow Lineage & Model Registry
`make mlflow-log` (`scripts/log_mlflow_run.py`) logs runs to `mlruns/` (experiment `cis731-vocadito-hw12`) with full provenance tags (`git_sha=4dcdabbaab53`, `gold_data_sha256`, `silver_data_sha256`, `lockfile_sha256`, `dockerfile_sha256`) and exports `mlflow_export/runs_summary.json` and `.csv`:
* **Registered Model:** `vocadito-contour-rag-knn` **v1** (`Stage=Production`, `Alias=champion`), packaging the deduplicated `1,061`-chunk FAISS index (`15` duplicates removed) and temperature `T = 0.3182`.
* **Registry Reload Smoke Test:** Loaded via `mlflow.pyfunc.load_model("models:/vocadito-contour-rag-knn/1")` on CPU; `vocadito_39:A1:w0000` predicted `descending` (`conf = 0.7679`).

### VDB Serving Path & Smoke Test
`make serve-smoke` (`scripts/serve_cli.py --smoke-test`) validates the standalone VDB retrieval/classification CLI on CPU (`artifacts/serve_smoke_report.json`):
* **Status:** `PASSED` | **Index Size:** `1061` deduplicated chunks | **Latency:** `3.096 ms` per query.
* **Sample Query (`vocadito_39:A1:w0000`):** Predicted `descending` at calibrated confidence `0.7679` (`T = 0.3182`, probabilities sum to `1.0`).
* **Guardrails Verified:** `prompt_injection_blocked = True`, `out_of_range_midi_blocked = True`.

### Drift Monitoring (PSI / KS) & Runbook
`make drift-check` (`scripts/check_drift.py`, documented in `drift_runbook.md`) computes Population Stability Index (`PSI >= 0.10` warning, `PSI >= 0.25` critical) and two-sample Kolmogorov-Smirnov tests (`p < 0.05` warning, Bonferroni `p < 0.00135` critical) across all 37 features (`artifacts/drift_report.json`):

| Distribution Comparison | Ref / Cur `n` | Status | Max PSI (Top Feature) | Feature Alerts |
| :--- | :---: | :---: | :---: | :---: |
| Silver Pool (Ref) vs. Adjudicated Gold (Cur) | 1076 / 50 | **CRITICAL** | `0.5943` (`pc_10`) | 13 warn / 5 crit |
| Silver Early Cohort (t=0..2) vs. Late Cohort (t=6..9) | 465 / 262 | **CRITICAL** | `0.3795` (`iv_-5`) | 10 warn / 7 crit |
| Synthetic Alarm Check: Gold vs. +2-Semitone Transposed Gold | 50 / 50 | **CRITICAL** | `1.3397` (`pc_7`) | 2 warn / 8 crit |

The `Silver vs. Gold` critical alert on `pc_10` (`PSI = 0.5943`) and the synthetic `+2`-semitone alarm on `pc_7` (`PSI = 1.3397`) empirically verify that the drift monitor detects key/register shift immediately, triggering the remediation steps in `drift_runbook.md` (input hygiene check, `pc_*` vs. `iv_*` diagnosis, OOF temperature recalibration on fresh `source=gold`, and re-running `make verify` before updating the `champion` alias).

---

## GenAI Audit

Yes — the **Generative AI Kit (v3.3)** was used under the "Grammarly on Steroids" policy across HW 12 to structure the integration audit, scaffold `scripts/verify_pipeline.py`, `Makefile`, `reproduce.md`, `.github/workflows/verify.yml`, `scripts/log_mlflow_run.py`, `scripts/serve_cli.py`, `scripts/check_drift.py`, and `drift_runbook.md`, and synthesize this technical report strictly from verified local files (`results.json`, `mlflow_export/runs_summary.json`, `artifacts/serve_smoke_report.json`, `artifacts/drift_report.json`, `attestation.md`, and upstream PS 6/MP 9/MP 10/PS 11 deliverables). All code execution, digest pinning, human gold annotations (`source=gold`), and metric verifications were executed locally by the author on the pinned CPU DevContainer. The complete assistance transcript is submitted in `GenAI.pdf`.
