import json
import re
from pathlib import Path

import faiss
import numpy as np
from scipy.stats import ks_2samp

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_DIR = REPO_ROOT / "notebooks"
ART_DIR = REPO_ROOT / "artifacts"
ART_DIR.mkdir(exist_ok=True)

FEATURE_NAMES = [f"pc_{i}" for i in range(12)] + [f"iv_{d:+d}" for d in range(-12, 13)]
PSI_WARN = 0.10
PSI_CRIT = 0.25
KS_ALPHA = 0.05
BIN_EDGES = np.array([-1e-9, 1e-9, 0.10, 0.20, 0.30, 0.50, 1.0 + 1e-9])


def compute_embedding(notes: list[int]) -> np.ndarray:
    vec = np.zeros(37, dtype=np.float32)
    for note in notes:
        vec[note % 12] += 1.0
    for i in range(1, len(notes)):
        iv = max(-12, min(12, notes[i] - notes[i - 1]))
        vec[12 + iv + 12] += 1.0
    return vec


def embed_records(recs: list[dict], transpose: int = 0) -> np.ndarray:
    vecs = np.vstack([
        compute_embedding([int(n) + transpose for n in r["text"].split()]) for r in recs
    ]).astype(np.float32)
    faiss.normalize_L2(vecs)
    return vecs


def compute_psi(ref_col: np.ndarray, cur_col: np.ndarray, eps: float = 1e-6) -> float:
    ref_hist, _ = np.histogram(ref_col, bins=BIN_EDGES)
    cur_hist, _ = np.histogram(cur_col, bins=BIN_EDGES)
    ref_p = np.clip(ref_hist / max(len(ref_col), 1), eps, 1.0)
    cur_p = np.clip(cur_hist / max(len(cur_col), 1), eps, 1.0)
    ref_p /= ref_p.sum()
    cur_p /= cur_p.sum()
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def audit_pair(name: str, X_ref: np.ndarray, X_cur: np.ndarray) -> dict:
    feat_rows = []
    for j, fname in enumerate(FEATURE_NAMES):
        psi = compute_psi(X_ref[:, j], X_cur[:, j])
        ks_stat, ks_p = ks_2samp(X_ref[:, j], X_cur[:, j])
        status = "CRITICAL" if (psi >= PSI_CRIT or ks_p < KS_ALPHA / len(FEATURE_NAMES)) else (
            "WARNING" if (psi >= PSI_WARN or ks_p < KS_ALPHA) else "OK"
        )
        feat_rows.append({
            "feature": fname,
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_p": round(float(ks_p), 6),
            "status": status,
        })

    feat_rows.sort(key=lambda r: r["psi"], reverse=True)
    max_psi = feat_rows[0]["psi"]
    n_warn = sum(1 for r in feat_rows if r["status"] == "WARNING")
    n_crit = sum(1 for r in feat_rows if r["status"] == "CRITICAL")
    overall = "CRITICAL" if n_crit > 0 else ("WARNING" if n_warn > 0 else "OK")
    return {
        "comparison": name,
        "n_ref": int(len(X_ref)),
        "n_cur": int(len(X_cur)),
        "overall_status": overall,
        "max_psi": max_psi,
        "top_drifting_feature": feat_rows[0]["feature"],
        "n_warning_features": n_warn,
        "n_critical_features": n_crit,
        "top5_features": feat_rows[:5],
    }


def extract_cohort_bin(chunk_id: str) -> int:
    m = re.search(r":w(\d+)$", str(chunk_id))
    return min((int(m.group(1)) // 6) if m else 0, 9)


def main() -> None:
    gold_recs = [json.loads(l) for l in (NB_DIR / "gold_adjudicated.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    silver_recs = [json.loads(l) for l in (NB_DIR / "silver_pool_expanded.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    X_silver = embed_records(silver_recs)
    X_gold = embed_records(gold_recs)

    early_recs = [r for r in silver_recs if extract_cohort_bin(r["chunk_id"]) <= 2]
    late_recs = [r for r in silver_recs if extract_cohort_bin(r["chunk_id"]) >= 6]
    X_early = embed_records(early_recs)
    X_late = embed_records(late_recs)

    # Synthetic +2 semitone transposition stress test (tests pitch-class shortcut sensitivity)
    X_gold_transposed = embed_records(gold_recs, transpose=2)

    results = {
        "thresholds": {
            "psi_warning": PSI_WARN,
            "psi_critical": PSI_CRIT,
            "ks_alpha": KS_ALPHA,
            "ks_bonferroni_critical": round(KS_ALPHA / len(FEATURE_NAMES), 6),
        },
        "checks": [
            audit_pair("Silver Pool (Ref) vs. Adjudicated Gold (Cur)", X_silver, X_gold),
            audit_pair("Silver Early Cohort (t=0..2) vs. Late Cohort (t=6..9)", X_early, X_late),
            audit_pair("Synthetic Alarm Check: Gold vs. +2-Semitone Transposed Gold", X_gold, X_gold_transposed),
        ],
    }

    (ART_DIR / "drift_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("=== PSI & KS Drift Monitoring Report ===")
    for c in results["checks"]:
        print(
            f"[{c['overall_status']:8s}] {c['comparison']} | "
            f"max_PSI={c['max_psi']:.4f} ({c['top_drifting_feature']}) | "
            f"warn={c['n_warning_features']}, crit={c['n_critical_features']}"
        )
    print("Saved artifacts/drift_report.json")


if __name__ == "__main__":
    main()
