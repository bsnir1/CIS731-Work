# Reproducing HW 12 Results on the CPU Baseline

## 1. Environment Setup (Digest-Pinned CPU DevContainer)
1. Open the repository in VS Code and select **Dev Containers: Reopen in Container** (uses `.devcontainer/Dockerfile` with SHA-256 digest-pinned base image and frozen `requirements.lock`).
2. All pipeline stages force CPU execution (`CUDA_VISIBLE_DEVICES=""`); no GPU is required.

## 2. One-Command Verification (`make verify`)
From the repository root (`/workspaces/MP2`):
```bash
make verify
```
This deterministically validates:
- `.devcontainer/Dockerfile` `@sha256:` image digest pin and `requirements.lock` SHA-256 checksum.
- The 50-200 gold-standard range gate (`notebooks/gold_adjudicated.jsonl`, `n=50`), silver-pool floor (`n=1,076`), zero PII/lyric tokens, and CIS 731 ontology/schema artifacts.
- All `deal` contract tests in `notebooks/tests/test_harness.py` (`pytest`).
- Exact CPU reproduction (within `1e-3`) of calibrated `RAG-KNN (k=5)` Accuracy (`0.380`), Macro-F1 (`0.3804`), uncalibrated ECE-10 (`0.2820`), and 4-fold OOF temperature-scaled ECE-10 (`0.2040`) against `notebooks/results.json`.

## 3. MLflow Lineage, VDB Serving Smoke Test, & Drift Check
```bash
make mlflow-log    # Logs runs, hashes, and registers vocadito-contour-rag-knn in MLflow
make serve-smoke   # Runs the VDB CLI retrieval/classification smoke test + injection guardrail
make drift-check   # Computes PSI and KS drift across 37-dim pitch/interval features
```
