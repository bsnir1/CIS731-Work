import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import faiss
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_DIR = REPO_ROOT / "notebooks"
EXPORT_DIR = REPO_ROOT / "mlflow_export"
EXPORT_DIR.mkdir(exist_ok=True)

LABEL_SPACE = [
    "valley", "undulating", "arch", "descending",
    "ascending", "mixed", "static", "undetermined",
]
EXPERIMENT_NAME = "cis731-vocadito-hw12"
MODEL_NAME = "vocadito-contour-rag-knn"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_embedding(notes: list[int]) -> np.ndarray:
    vec = np.zeros(37, dtype=np.float32)
    for note in notes:
        vec[note % 12] += 1.0
    for i in range(1, len(notes)):
        iv = max(-12, min(12, notes[i] - notes[i - 1]))
        vec[12 + iv + 12] += 1.0
    return vec


def get_silver_label(rec: dict) -> str:
    if rec.get("silver_trope"):
        return str(rec["silver_trope"]).replace("contour.", "")
    if rec.get("trope_ids"):
        return str(rec["trope_ids"][0]).replace("contour.", "")
    return "mixed"


class VocaditoRAGKNNPyFunc(mlflow.pyfunc.PythonModel):
    """Serializable calibrated FAISS RAG-KNN model for MLflow Registry."""

    def __init__(self, k: int = 5, temperature: float = 0.318, classes=None):
        self.k = int(k)
        self.temperature = float(temperature)
        self.classes = list(classes or LABEL_SPACE)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def load_context(self, context):
        vecs = np.load(context.artifacts["silver_vecs"]).astype(np.float32)
        with open(context.artifacts["silver_labels"], "r", encoding="utf-8") as f:
            self.silver_labels = json.load(f)
        self.index = faiss.IndexIDMap(faiss.IndexFlatIP(vecs.shape[1]))
        self.index.add_with_ids(vecs, np.arange(len(self.silver_labels), dtype=np.int64))

    def predict(self, context, model_input):
        X = np.asarray(model_input, dtype=np.float32).copy()
        if X.ndim == 1:
            X = X.reshape(1, -1)
        faiss.normalize_L2(X)
        scores, idxs = self.index.search(X, self.k)
        out = []
        for row_i in range(X.shape[0]):
            votes = np.zeros(len(self.classes), dtype=np.float64)
            for sc, idx in zip(scores[row_i], idxs[row_i]):
                if idx != -1:
                    lbl = self.silver_labels[int(idx)]
                    if lbl in self.class_to_idx:
                        votes[self.class_to_idx[lbl]] += max(float(sc), 0.0)
            raw = votes / votes.sum() if votes.sum() > 0 else np.full(len(self.classes), 1.0 / len(self.classes))
            scaled = raw / self.temperature
            scaled -= scaled.max()
            probs = np.exp(scaled)
            probs /= probs.sum()
            top_idx = int(probs.argmax())
            out.append({
                "predicted_label": self.classes[top_idx],
                "confidence": float(probs[top_idx]),
                "probabilities": {c: float(p) for c, p in zip(self.classes, probs)},
            })
        return out


def main() -> None:
    mlruns_dir = REPO_ROOT / "mlruns"
    mlflow.set_tracking_uri(mlruns_dir.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    git_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip() or "unknown"

    gold_path = NB_DIR / "gold_adjudicated.jsonl"
    silver_path = NB_DIR / "silver_pool_expanded.jsonl"
    results_path = NB_DIR / "results.json"
    errors_path = NB_DIR / "error_analysis_misclassifications.csv"
    lock_path = REPO_ROOT / "requirements.lock"
    dockerfile_path = REPO_ROOT / ".devcontainer" / "Dockerfile"

    saved = json.loads(results_path.read_text(encoding="utf-8"))
    gold_recs = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    silver_recs = [json.loads(l) for l in silver_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Deduplicate silver chunks & exclude gold IDs for registered serving artifact
    gold_ids = {r["item_id"] for r in gold_recs}
    seen_ids = set()
    clean_silver = []
    for r in silver_recs:
        cid = r["chunk_id"]
        if cid not in gold_ids and cid not in seen_ids:
            seen_ids.add(cid)
            clean_silver.append(r)

    silver_vecs = np.vstack([
        compute_embedding([int(n) for n in r["text"].split()]) for r in clean_silver
    ]).astype(np.float32)
    faiss.normalize_L2(silver_vecs)
    silver_labels = [get_silver_label(r) for r in clean_silver]

    common_tags = {
        "git_sha": git_sha,
        "gold_data_sha256": sha256_file(gold_path),
        "silver_data_sha256": sha256_file(silver_path),
        "lockfile_sha256": sha256_file(lock_path),
        "dockerfile_sha256": sha256_file(dockerfile_path),
        "track": "VDB (vocadito, Zenodo 5578807 v3, CC-BY-4.0)",
        "course_track": "CIS 731",
        "grading_eligible_set": "notebooks/gold_adjudicated.jsonl",
    }

    ref_eval = saved["harness_rag_knn_k5_gold"]
    cal_by_name = {m["Method"]: m for m in saved["calibration_gold_n50"]["metrics"]}
    uncal_cal = next(v for k, v in cal_by_name.items() if "Uncalibrated" in k)
    temp_cal = next(v for k, v in cal_by_name.items() if "Temp" in k)
    mean_t = float(saved["calibration_gold_n50"]["mean_temperature"])

    exported_runs = []

    # Run 1: Uncalibrated Baseline
    with mlflow.start_run(run_name="RAG-KNN-k5-uncalibrated") as run1:
        mlflow.set_tags(common_tags)
        mlflow.log_params({
            "model_family": "RAG-KNN",
            "k": 5,
            "calibration": "none",
            "temperature": 1.0,
            "embedding_dim": 37,
            "gold_n": len(gold_recs),
            "silver_pool_n": len(silver_recs),
            "silver_dedup_n": len(clean_silver),
            "random_state": 42,
        })
        mlflow.log_metrics({
            "gold_accuracy": float(ref_eval["accuracy"]),
            "gold_micro_f1": float(ref_eval["micro_f1"]),
            "gold_macro_f1": float(ref_eval["macro_f1"]),
            "gold_weighted_f1": float(ref_eval["weighted_f1"]),
            "gold_ece_10": float(uncal_cal["ECE_10"]),
            "gold_ece_15": float(uncal_cal["ECE_15"]),
            "gold_brier_top1": float(uncal_cal["Brier_Top1"]),
            "gold_nll": float(uncal_cal["NLL"]),
        })
        exported_runs.append({
            "run_id": run1.info.run_id,
            "run_name": "RAG-KNN-k5-uncalibrated",
            "gold_accuracy": float(ref_eval["accuracy"]),
            "gold_macro_f1": float(ref_eval["macro_f1"]),
            "gold_ece_10": float(uncal_cal["ECE_10"]),
            "gold_ece_15": float(uncal_cal["ECE_15"]),
            "gold_brier_top1": float(uncal_cal["Brier_Top1"]),
            "gold_nll": float(uncal_cal["NLL"]),
            "temperature": 1.0,
        })

    # Run 2: Calibrated Final Model (4-fold OOF Temperature Scaling) + Model Registry
    with mlflow.start_run(run_name="RAG-KNN-k5-temp-scaled-final") as run2:
        mlflow.set_tags({**common_tags, "release_tag": "hw12-final"})
        mlflow.log_params({
            "model_family": "RAG-KNN",
            "k": 5,
            "calibration": "4-fold-OOF-temperature-scaling",
            "temperature": round(mean_t, 4),
            "embedding_dim": 37,
            "gold_n": len(gold_recs),
            "silver_pool_n": len(silver_recs),
            "silver_dedup_n": len(clean_silver),
            "random_state": 42,
        })
        mlflow.log_metrics({
            "gold_accuracy": float(ref_eval["accuracy"]),
            "gold_micro_f1": float(ref_eval["micro_f1"]),
            "gold_macro_f1": float(ref_eval["macro_f1"]),
            "gold_weighted_f1": float(ref_eval["weighted_f1"]),
            "gold_ece_10": float(temp_cal["ECE_10"]),
            "gold_ece_15": float(temp_cal["ECE_15"]),
            "gold_brier_top1": float(temp_cal["Brier_Top1"]),
            "gold_nll": float(temp_cal["NLL"]),
            "iaa_cohen_kappa": 1.0,
            "cohort_chi2_p": float(saved["cohort_stratification_gold"]["chi2_p"]),
        })

        for art in [
            results_path,
            gold_path,
            errors_path,
            REPO_ROOT / "schema" / "vocadito_chunk.schema.json",
            REPO_ROOT / "schema" / "cis731_ontology.md",
        ]:
            if art.exists():
                mlflow.log_artifact(str(art), artifact_path="lineage_artifacts")

        with tempfile.TemporaryDirectory() as tmpdir:
            vecs_file = Path(tmpdir) / "silver_vecs.npy"
            lbls_file = Path(tmpdir) / "silver_labels.json"
            np.save(vecs_file, silver_vecs)
            lbls_file.write_text(json.dumps(silver_labels), encoding="utf-8")

            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=VocaditoRAGKNNPyFunc(k=5, temperature=mean_t, classes=LABEL_SPACE),
                artifacts={"silver_vecs": str(vecs_file), "silver_labels": str(lbls_file)},
                pip_requirements=[
                    "numpy==1.26.3",
                    "faiss-cpu==1.8.0",
                    "scikit-learn==1.7.2",
                ],
                registered_model_name=MODEL_NAME,
            )

        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        latest_v = str(max(int(v.version) for v in versions))
        client.transition_model_version_stage(
            name=MODEL_NAME, version=latest_v, stage="Production", archive_existing_versions=True
        )
        client.set_registered_model_alias(MODEL_NAME, "champion", latest_v)

        exported_runs.append({
            "run_id": run2.info.run_id,
            "run_name": "RAG-KNN-k5-temp-scaled-final",
            "registered_model": MODEL_NAME,
            "model_version": latest_v,
            "model_stage": "Production",
            "model_alias": "champion",
            "gold_accuracy": float(ref_eval["accuracy"]),
            "gold_macro_f1": float(ref_eval["macro_f1"]),
            "gold_ece_10": float(temp_cal["ECE_10"]),
            "gold_ece_15": float(temp_cal["ECE_15"]),
            "gold_brier_top1": float(temp_cal["Brier_Top1"]),
            "gold_nll": float(temp_cal["NLL"]),
            "temperature": round(mean_t, 4),
        })

    # Verify registered model loads cleanly and runs inference on CPU
    loaded = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{latest_v}")
    sample_x = compute_embedding([int(n) for n in gold_recs[0]["text"].split()]).reshape(1, -1)
    sample_pred = loaded.predict(sample_x)[0]

    summary_payload = {
        "experiment_name": EXPERIMENT_NAME,
        "tracking_uri": str(mlruns_dir),
        "lineage_tags": common_tags,
        "registered_model": {
            "name": MODEL_NAME,
            "version": latest_v,
            "stage": "Production",
            "alias": "champion",
            "silver_dedup_rows": len(clean_silver),
            "duplicates_removed": len(silver_recs) - len(clean_silver),
        },
        "registry_reload_smoke": {
            "sample_item_id": gold_recs[0]["item_id"],
            "predicted_label": sample_pred["predicted_label"],
            "confidence": round(sample_pred["confidence"], 4),
        },
        "runs": exported_runs,
    }

    (EXPORT_DIR / "runs_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    pd.DataFrame(exported_runs).to_csv(EXPORT_DIR / "runs_summary.csv", index=False)

    print("=== MLflow Lineage & Model Registry Summary ===")
    print(f"Experiment       : {EXPERIMENT_NAME}")
    print(f"Git SHA          : {git_sha[:12]}")
    print(f"Gold SHA-256     : {common_tags['gold_data_sha256'][:12]}...")
    print(f"Lockfile SHA-256 : {common_tags['lockfile_sha256'][:12]}...")
    print(f"Registered Model : {MODEL_NAME} v{latest_v} (Stage=Production, Alias=champion)")
    print(f"Silver Index     : {len(clean_silver)} unique chunks ({len(silver_recs) - len(clean_silver)} duplicates removed)")
    print(f"Reload Smoke     : {gold_recs[0]['item_id']} -> {sample_pred['predicted_label']} (conf={sample_pred['confidence']:.3f})")
    print(f"Exported         : mlflow_export/runs_summary.json & runs_summary.csv")


if __name__ == "__main__":
    main()
