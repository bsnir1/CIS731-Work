import deal
import numpy as np
import pytest
from harness.evaluate import compute_ece, evaluate, validate_proba


class DummyProbModel:
    classes_ = ["arch", "valley", "undulating"]

    def __init__(self, probs):
        self._probs = np.asarray(probs, dtype=np.float64)

    def predict_proba(self, X):
        return self._probs

    def predict(self, X):
        idx = self._probs.argmax(axis=1)
        return np.array([self.classes_[i] for i in idx])


def test_evaluate_valid_probabilistic_model():
    probs = [
        [0.8, 0.1, 0.1],
        [0.1, 0.7, 0.2],
        [0.2, 0.2, 0.6],
        [0.6, 0.3, 0.1],
    ]
    model = DummyProbModel(probs)
    X = np.zeros((4, 37))
    y = ["arch", "valley", "undulating", "valley"]

    res = evaluate(model, X, y, labels=model.classes_, source="gold", grading_eligible=True)
    assert res["n"] == 4
    assert np.sum(res["confusion_matrix"]) == 4
    assert np.isclose(res["accuracy"], 0.75)
    for k in ["accuracy", "micro_f1", "macro_f1", "weighted_f1", "ece_10", "ece_15", "brier_top1"]:
        assert 0.0 <= res[k] <= 1.0


def test_silver_guard_blocks_grading_eligible():
    model = DummyProbModel([[0.5, 0.3, 0.2]])
    with pytest.raises(deal.PreContractError):
        evaluate(model, np.zeros((1, 37)), ["arch"], source="silver", grading_eligible=True)


def test_empty_input_fails_precondition():
    model = DummyProbModel(np.empty((0, 3)))
    with pytest.raises(deal.PreContractError):
        evaluate(model, np.empty((0, 37)), [])


def test_bad_probabilities_rejected():
    bad_sum = DummyProbModel([[0.5, 0.5, 0.5]])
    with pytest.raises(ValueError):
        evaluate(bad_sum, np.zeros((1, 37)), ["arch"])

    neg_prob = DummyProbModel([[-0.1, 0.6, 0.5]])
    assert not validate_proba(neg_prob.predict_proba(None))


def test_ece_perfect_calibration():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_idx = np.array([0, 1])
    assert np.isclose(compute_ece(probs, y_idx, n_bins=10), 0.0)
