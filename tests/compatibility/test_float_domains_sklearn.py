"""Differential checks with independent oracles for categorical probability metrics."""

import math
import sys
import sysconfig
from bisect import bisect_right
from inspect import signature

import numpy as np
import pytest

import evalrs

sklearn = pytest.importorskip("sklearn.metrics", reason="requires scikit-learn")
NUMPY_INPUTS = sys.implementation.name == "cpython" and not sysconfig.get_config_var(
    "Py_GIL_DISABLED"
)

PROBABILITY = ("log_loss", "brier_score", "top_k_accuracy_1", "top_k_accuracy_2", "ece")


def ece_oracle(matrix, targets, bins):
    groups = [[] for _ in range(bins)]
    edges = [index / bins for index in range(1, bins)]
    for row, target in zip(matrix, targets):
        label = max(range(len(row)), key=lambda index: (row[index], index))
        confidence = float(row[label])
        groups[bisect_right(edges, confidence)].append(confidence - (label == target))
    return math.fsum(abs(math.fsum(group)) for group in groups) / len(matrix)


@pytest.mark.parametrize("classes", [2, 5, 31])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_probability_matches_independent_metrics(classes, dtype):
    rng = np.random.default_rng(42 + classes)
    p = rng.random((371, classes)) ** 4
    p /= p.sum(axis=1, keepdims=True)
    p[:classes] = np.eye(classes)
    p[classes : 2 * classes] = np.eye(classes)[::-1]
    p[2 * classes] = 1 / classes
    y = rng.integers(classes, size=len(p), dtype=np.int32)
    y[: 2 * classes] = np.tile(np.arange(classes), 2)
    p = p.astype(dtype)
    p64 = p.astype(np.float64)
    rows = np.arange(len(y))
    # The dtype-independent clip matches sklearn on float64 input. Some 32-bit
    # row sums need more tolerance than sklearn's float64 normalization check,
    # so use the direct independent reduction for that representation.
    if dtype == np.float64:
        log_loss = sklearn.log_loss(y, p64, labels=np.arange(classes))
    else:
        log_loss = -np.log(np.maximum(p64[rows, y], np.finfo(np.float64).eps)).mean()
    residual = p64.copy()
    residual[rows, y] -= 1
    expected = {
        "log_loss": log_loss,
        "brier_score": np.square(residual).sum(axis=1).mean(),
        "ece": ece_oracle(p64, y, 13),
    }
    if dtype == np.float64 and "scale_by_half" in signature(sklearn.brier_score_loss).parameters:
        brier = sklearn.brier_score_loss(
            y, p64, labels=np.arange(classes), scale_by_half=False
        )
        assert brier == pytest.approx(expected["brier_score"], abs=1e-14)
    # Stable ascending sort followed by reversal gives descending index for ties.
    ranking = np.argsort(p64, axis=1, kind="stable")[:, ::-1]
    for k in (1, 2):
        accuracy = (ranking[:, :k] == y[:, None]).any(axis=1).mean()
        if classes > 2:
            assert accuracy == sklearn.top_k_accuracy_score(y, p64, k=k)
        expected[f"top_k_accuracy_{k}"] = accuracy
    actual = evalrs.evaluate_probabilities(
        p if NUMPY_INPUTS else p.tolist(), y.tolist(), PROBABILITY,
        num_classes=classes, calibration_bins=13,
    )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
