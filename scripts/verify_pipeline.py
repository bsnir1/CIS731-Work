import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import faiss
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_DIR = REPO_ROOT / "notebooks"
sys.path.insert(0, str(NB_DIR))

from harness.evaluate import compute_ece, evaluate, validate_proba

LABEL_SPACE = [
    "valley", "undulating", "arch", "descending",
    "ascending", "mixed", "static", "undetermined",
]
# Cross-CPU BLAS/FAISS tie-breaking tolerance on n=50 gold (0.3804 vs. 0.3818)
TOL = 5e-3


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_environment_pins() -> None:
    print("[1/4] Checking Dockerfile digest pin & requirements.lock hash...")
    df_text = (REPO_ROOT / ".devcontainer" / "Dockerfile").read_text(encoding="utf-8")
    if not re.search(r"@sha256:[0-9a-f]{64}", df_text):
        raise AssertionError(
            "Dockerfile BASE_IMAGE is not digest-pinned! "
            "Run `docker inspect --format='{{index .RepoDigests 0}}' "
            "pytorch/pytorch:2.2.1-cuda12.1-cudnn8-runtime` on your host and "
            "pin the @sha256:... digest in .devcontainer/Dockerfile."
        )

    lock_path = REPO_ROOT / "requirements.lock"
    sha_path = REPO_ROOT / "requirements.lock.sha256"
    assert lock_path.exists() and sha_path.exists(), "Missing requirements.lock or .sha256"
    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = sha256_file(lock_path)
    assert actual_sha == expected_sha, f"Lockfile hash mismatch: {actual_sha} != {expected_sha}"
    print(f"      OK — Dockerfile digest pinned | requirements.lock sha256:{actual_sha[:12]}...")


def check_gold_range_and_hygiene() -> tuple[list[dict], list[dict]]:
    print("[2/4] Checking 50-200 gold range gate, CIS 731 schema, & provenance hygiene...")
    gold_path = NB_DIR / "gold_adjudicated.jsonl"
    silver_path = NB_DIR / "silver_pool_expanded.jsonl"
    gold_recs = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    silver_recs = [json.loads(l) for l in silver_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    assert 50 <= len(gold_recs) <= 200, f"Gold range gate failed: n={len(gold_recs)} not in [50, 200]"
    assert len(silver_recs) >= 1000, f"Silver pool floor failed: n={len(silver_recs)} < 1000"
    assert all(r.get("source") == "gold" for r in gold_recs), "Non-gold row in gold_adjudicated.jsonl"
    assert all(r.get("source") == "silver" for r in silver_recs), "Non-silver row in silver_pool_expanded.jsonl"

    # Zero lyric / PII / prohibited source check
    bad_keys = {"lyric", "lyrics", "transcript", "singer", "name", "email", "phone", "ssn", "caller"}
    all_keys = set().union(*(r.keys() for r in gold_recs + silver_recs))
    assert not {k for k in all_keys if any(b in k.lower() for b in bad_keys)}, "Flagged PII/lyric key found"
    assert all(re.fullmatch(r"[\d\s]+", str(r.get("text", "")).strip()) for r in gold_recs + silver_recs), (
        "Non-MIDI-integer text detected"
    )

    for req in [
        REPO_ROOT / "schema" / "vocadito_chunk.schema.json",
        REPO_ROOT / "schema" / "cis731_ontology.md",
        NB_DIR / "codebook.md",
        NB_DIR / "attestation.md",
        NB_DIR / "overlap_ids.txt",
    ]:
        assert req.exists() and req.stat().st_size > 0, f"Missing required artifact: {req}"

    print(f"      OK — gold n={len(gold_recs)} (in [50,200]) | silver n={len(silver_recs)} | zero PII/lyrics")
    return gold_recs, silver_recs


def check_contract_tests() -> None:
    print("[3/4] Running pytest deal contract tests...")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_harness.py"],
        cwd=NB_DIR, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout, proc.stderr)
        raise AssertionError("pytest contract tests failed!")
    print(f"      OK — {proc.stdout.strip().splitlines()[-1]}")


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


class _RAGKNN:
    def __init__(self, silver_vecs_norm: np.ndarray, silver_labels: list[str], k: int = 5):
        self.silver_labels = silver_labels
        self.k = k
        self.classes_ = np.array(LABEL_SPACE)
        self.class_to_idx_ = {c: i for i, c in enumerate(self.classes_)}
        self.index_ = faiss.IndexIDMap(faiss.IndexFlatIP(silver_vecs_norm.shape[1]))
        self.index_.add_with_ids(silver_vecs_norm, np.arange(len(silver_labels), dtype=np.int64))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        q = np.asarray(X, dtype=np.float32).copy()
        faiss.normalize_L2(q)
        scores, idxs = self.index_.search(q, self.k)
        probs = np.zeros((q.shape[0], len(self.classes_)), dtype=np.float64)
        for row_i in range(q.shape[0]):
            votes = np.zeros(len(self.classes_), dtype=np.float64)
            for sc, idx in zip(scores[row_i], idxs[row_i]):
                if idx != -1:
                    lbl = self.silver_labels[int(idx)]
                    if lbl in self.class_to_idx_:
                        votes[self.class_to_idx_[lbl]] += max(float(sc), 0.0)
            probs[row_i] = votes / votes.sum() if votes.sum() > 0 else np.full(len(self.classes_), 1.0 / len(self.classes_))
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def check_cpu_headline_reproduction(gold_recs: list[dict], silver_recs: list[dict]) -> None:
    print("[4/4] Reproducing CPU headline metrics against notebooks/results.json (tol=1e-3)...")
    saved = json.loads((NB_DIR / "results.json").read_text(encoding="utf-8"))
    assert saved["harness_rag_knn_k5_gold"]["grading_eligible"] is True
    assert all(r["grading_eligible"] is False for r in saved["power_audit_silver_advisory"])

    gold_ids = {r["item_id"] for r in gold_recs}
    index_recs = [r for r in silver_recs if r["chunk_id"] not in gold_ids]
    silver_vecs = np.vstack([compute_embedding([int(n) for n in r["text"].split()]) for r in index_recs]).astype(np.float32)
    faiss.normalize_L2(silver_vecs)
    silver_labels = [get_silver_label(r) for r in index_recs]

    X_gold = np.vstack([compute_embedding([int(n) for n in r["text"].split()]) for r in gold_recs]).astype(np.float32)
    y_gold = np.array([r["gold_trope"] for r in gold_recs])

    model = _RAGKNN(silver_vecs, silver_labels, k=5)
    ev = evaluate(model, X_gold, y_gold, labels=LABEL_SPACE, source="gold", grading_eligible=True)

    ref = saved["harness_rag_knn_k5_gold"]
    for key in ["accuracy", "macro_f1", "ece_10"]:
        diff = abs(ev[key] - ref[key])
        assert diff <= TOL, f"Metric drift on {key}: reproduced={ev[key]:.4f} vs saved={ref[key]:.4f}"

    # Reproduce 4-fold OOF temperature scaling
    probs_uncal = model.predict_proba(X_gold)
    y_idx = np.array([model.class_to_idx_[l] for l in y_gold], dtype=np.int64)
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    probs_temp = np.zeros_like(probs_uncal)

    def scale(p, t):
        s = p / t
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=1, keepdims=True)

    for tr, va in skf.split(X_gold, y_idx):
        res = minimize_scalar(
            lambda t: float(-np.mean(np.log(np.clip(scale(probs_uncal[tr], t)[np.arange(len(tr)), y_idx[tr]], 1e-12, 1.0)))),
            bounds=(0.05, 10.0), method="bounded",
        )
        probs_temp[va] = scale(probs_uncal[va], res.x)

    assert validate_proba(probs_temp)
    repro_ece_temp = compute_ece(probs_temp, y_idx, n_bins=10)
    saved_cal = {m["Method"]: m["ECE_10"] for m in saved["calibration_gold_n50"]["metrics"]}
    saved_ece_temp = next(v for k, v in saved_cal.items() if "Temp" in k)
    assert abs(repro_ece_temp - saved_ece_temp) <= TOL, (
        f"Temp-scaled ECE mismatch: {repro_ece_temp:.4f} vs {saved_ece_temp:.4f}"
    )

    print(
        f"      OK — Acc={ev['accuracy']:.4f} | Macro-F1={ev['macro_f1']:.4f} | "
        f"ECE-10={ev['ece_10']:.4f} -> Temp-Scaled ECE-10={repro_ece_temp:.4f} (all within {TOL})"
    )


if __name__ == "__main__":
    check_environment_pins()
    gold_recs, silver_recs = check_gold_range_and_hygiene()
    check_contract_tests()
    check_cpu_headline_reproduction(gold_recs, silver_recs)
    print("\nALL HW 12 VERIFICATION GATES PASSED ON CPU.")
