# Vocadito VDB Drift-Monitoring Runbook (PSI & KS)

## 1. Monitoring Scope & Cadence
- **Monitored Features:** All 37 L2-normalized embedding dimensions (`pc_0..pc_11` absolute pitch classes and `iv_-12..iv_+12` melodic intervals).
- **Command:** `make drift-check` (executes `scripts/check_drift.py` and writes `artifacts/drift_report.json`).
- **Cadence:** Run on every new audio batch ingestion, FAISS index rebuild, or quarterly gold-set refresh.

## 2. Alert Thresholds
| Severity | Trigger Condition | Operational Action |
| :--- | :--- | :--- |
| **OK** | `PSI < 0.10` and `KS p >= 0.05` across all 37 features | Continue serving registered `vocadito-contour-rag-knn@champion`. |
| **WARNING** | `0.10 <= PSI < 0.25` or raw `KS p < 0.05` on any feature | Inspect `top5_features` in `artifacts/drift_report.json`; check whether shift is concentrated in `pc_*` (singer key/register shift) vs. `iv_*` (true contour shift). |
| **CRITICAL** | `PSI >= 0.25` or Bonferroni-corrected `KS p < 0.00135` (`0.05 / 37`) on any feature | Halt automatic model promotion; trigger remediation steps below. |

## 3. Remediation Playbook
1. **Verify Input Hygiene:** Confirm `sanitize_midi_sequence` is rejecting malformed/non-MIDI payloads and that no duplicate `chunk_id`s entered the FAISS index (PS 11 identified 15 duplicate rows in raw `silver_pool_expanded.jsonl`, deduplicated in `serve_cli.py`).
2. **Diagnose Key vs. Contour Drift:** If `CRITICAL` alerts fire predominantly on `pc_*` features (as demonstrated by the synthetic +2-semitone transposition alarm) while `iv_*` remains stable, key/register distribution has shifted—prioritize migrating to transposition-invariant interval-only (`iv_*`) embeddings.
3. **Recalibrate Confidence:** Refit 4-fold out-of-fold temperature scaling (`T`) on a fresh human-adjudicated gold slice (`source=gold`, never `source=silver`) if 10-bin ECE exceeds `0.25`.
4. **Re-Verify & Re-Register:** Re-run `make verify`, `make mlflow-log`, and `make serve-smoke` before updating the `champion` alias in MLflow.
