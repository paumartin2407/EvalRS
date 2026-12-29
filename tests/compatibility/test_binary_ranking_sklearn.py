"""Differential checks for shared exact ranking and threshold grouping."""

import sys
import sysconfig

import numpy as np
import pytest

import evalrs


sklearn = pytest.importorskip("sklearn.metrics", reason="requires scikit-learn")
NUMPY_SUPPORTED = (
    sys.implementation.name == "cpython" and not sysconfig.get_config_var("Py_GIL_DISABLED")
)
METRICS = ("roc_auc", "average_precision")


@pytest.mark.parametrize("seed", [41, 42, 44])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("distinct_scores", [3, 25, None])
def test_matches_independent_metrics(seed, dtype, distinct_scores):
    rng = np.random.default_rng(seed)
    scores = (
        rng.normal(size=379)
        if distinct_scores is None
        else rng.integers(distinct_scores, size=379)
    ).astype(dtype)
    labels = (rng.random(len(scores)) < 0.07).astype(np.int32)
    # Widen exactly before scoring. Some scikit-learn versions also use the
    # input width for precision and recall arithmetic.
    reference_scores = scores.astype(np.float64, copy=False)
    expected = {
        "roc_auc": sklearn.roc_auc_score(labels, reference_scores),
        "average_precision": sklearn.average_precision_score(labels, reference_scores),
    }
    actual = evalrs.evaluate_binary_scores(
        scores if NUMPY_SUPPORTED else scores.tolist(),
        labels.tolist(),
        METRICS,
    )
    assert actual == pytest.approx(expected, abs=1e-14, rel=1e-13)

    state = evalrs.BinaryRankingEvaluator(METRICS)
    # Reverse shard order to force ties to span updates and merges.
    for offset in reversed(range(0, len(scores), 17)):
        shard = evalrs.BinaryRankingEvaluator(["average_precision"])
        shard.update(scores[offset : offset + 17].tolist(), labels[offset : offset + 17].tolist())
        state.merge(shard)
    assert state.compute() == pytest.approx(expected, abs=1e-14, rel=1e-13)

    if distinct_scores is not None:
        transformed = (scores * 2 + 11).astype(dtype)
        result = evalrs.evaluate_binary_scores(transformed.tolist(), labels.tolist(), METRICS)
        assert result == actual
