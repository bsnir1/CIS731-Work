from typing import Any, Dict, Iterable, List, Optional
import deal
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def validate_proba(probs: np.ndarray, tol: float = 1e-6) -> bool:
    """Check that probability matrix is finite, non-negative, and row-normalized."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return False
    if not np.all(np.isfinite(arr)):
        return False
    if np.any(arr < -tol):
        return False
    row_sums = arr.sum(axis=1)
    return bool(np.all(np.abs(row_sums - 1.0) <= tol))


@deal.pre(lambda probs, y_true_idx, n_bins=10: n_bins >= 2, message="n_bins must be >= 2")
@deal.pre(lambda probs, y_true_idx, n_bins=10: validate_proba(probs), message="Invalid probability matrix")
@deal.pre(lambda probs, y_true_idx, n_bins=10: len(probs) == len(y_true_idx), message="Length mismatch")
@deal.post(lambda r: 0.0 <= r <= 1.0, message="ECE must lie in [0, 1]")
def compute_ece(probs: np.ndarray, y_true_idx: np.ndarray, n_bins: int = 10) -> float:
    """Top-label multiclass Expected Calibration Error (ECE)."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true_idx = np.asarray(y_true_idx, dtype=np.int64)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true_idx).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_idx)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(np.clip(ece, 0.0, 1.0))


def _check_result_contracts(result: Dict[str, Any], n: int) -> bool:
    scalar_keys = ["accuracy", "micro_f1", "macro_f1", "weighted_f1"]
    for k in scalar_keys:
        v = result[k]
        if not (isinstance(v, float) and 0.0 <= v <= 1.0):
            return False
    for opt_k in ["ece_10", "ece_15", "brier_top1"]:
        if result.get(opt_k) is not None:
            v = result[opt_k]
            if not (isinstance(v, float) and 0.0 <= v <= 1.0):
                return False
    cm = np.asarray(result["confusion_matrix"], dtype=np.int64)
    if np.any(cm < 0) or int(cm.sum()) != n:
        return False
    return True


@deal.pre(lambda model, X, y, **kw: len(X) == len(y) and len(y) > 0,
          message="X and y must be non-empty and have equal length.")
@deal.pre(lambda model, X, y, **kw: not (kw.get("source", "gold") == "silver" and kw.get("grading_eligible", True)),
          message="Silver-labeled data must set grading_eligible=False.")
@deal.ensure(lambda _: _check_result_contracts(_.result, len(_.y)),
             message="Output metrics must lie in [0, 1] and confusion matrix must sum to n.")
def evaluate(
    model: Any,
    X: Any,
    y: Iterable[str],
    *,
    labels: Optional[List[str]] = None,
    source: str = "gold",
    grading_eligible: bool = True,
) -> Dict[str, Any]:
    """Unified MP 10 scoring harness with deal contracts."""
    y_true = np.asarray(list(y))
    y_pred = np.asarray(model.predict(X))
    if len(y_pred) != len(y_true):
        raise ValueError(f"Model returned {len(y_pred)} predictions for {len(y_true)} inputs.")

    eval_labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    present_labels = sorted(set(y_true) | set(y_pred))

    cm = confusion_matrix(y_true, y_pred, labels=eval_labels)
    acc = float(accuracy_score(y_true, y_pred))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0))

    ece_10 = None
    ece_15 = None
    brier_top1 = None

    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X), dtype=np.float64)
        if not validate_proba(probs):
            raise ValueError("predict_proba failed contract: values must be non-negative and rows sum to 1.0 within 1e-6.")
        model_classes = list(getattr(model, "classes_", eval_labels))
        class_to_idx = {c: i for i, c in enumerate(model_classes)}
        if all(lbl in class_to_idx for lbl in y_true):
            y_idx = np.array([class_to_idx[lbl] for lbl in y_true], dtype=np.int64)
            ece_10 = compute_ece(probs, y_idx, n_bins=10)
            ece_15 = compute_ece(probs, y_idx, n_bins=15)
            # Top-label Brier score (bounded in [0, 1])
            top_conf = probs.max(axis=1)
            top_correct = (probs.argmax(axis=1) == y_idx).astype(np.float64)
            brier_top1 = float(np.mean((top_conf - top_correct) ** 2))

    return {
        "n": int(len(y_true)),
        "source": source,
        "grading_eligible": bool(grading_eligible),
        "labels": eval_labels,
        "accuracy": acc,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "ece_10": ece_10,
        "ece_15": ece_15,
        "brier_top1": brier_top1,
        "confusion_matrix": cm.tolist(),
    }
