import inspect
import math
import sys
import sysconfig

import numpy as np
import pytest

import evalrs


METRICS = ("roc_auc", "average_precision")
NUMPY_SUPPORTED = (
    sys.implementation.name == "cpython" and not sysconfig.get_config_var("Py_GIL_DISABLED")
)
requires_numpy = pytest.mark.skipif(
    not NUMPY_SUPPORTED, reason="NumPy inputs require standard GIL-enabled CPython"
)


def test_signatures_and_metric_order():
    assert str(inspect.signature(evalrs.evaluate_binary_scores)) == "(scores, references, metrics)"
    assert str(inspect.signature(evalrs.BinaryRankingEvaluator)) == "(metrics)"
    assert str(inspect.signature(evalrs.BinaryRankingEvaluator.update)) == "(self, /, scores, references)"
    assert inspect.getdoc(evalrs.evaluate_binary_scores)
    assert inspect.getdoc(evalrs.BinaryRankingEvaluator)
    result = evalrs.evaluate_binary_scores(
        scores=[0.8, 0.8, 0.3, -1],
        references=(1, 0, 1, 0),
        metrics=METRICS[::-1],
    )
    assert tuple(result) == METRICS[::-1]
    assert result == pytest.approx({"roc_auc": 0.625, "average_precision": 7 / 12})


@pytest.mark.parametrize(
    ("scores", "labels", "roc_auc", "ap"),
    [
        ([], [], math.nan, math.nan),
        ([1, 2], [0, 0], math.nan, 0),
        ([1, 2], [1, 1], math.nan, 1),
        ([-0.0, 0.0, -0.0, 0.0], [1, 0, 0, 0], 0.5, 0.25),
        ([4, 3, 2, 1], [1, 1, 0, 0], 1, 1),
        ([4, 3, 2, 1], [0, 0, 1, 1], 0, 5 / 12),
        ([-sys.float_info.max, sys.float_info.max], [0, 1], 1, 1),
    ],
)
def test_degenerate_perfect_reversed_and_extreme_scores(scores, labels, roc_auc, ap):
    expected = {"roc_auc": roc_auc, "average_precision": ap}
    for metrics in (METRICS, METRICS[:1], METRICS[1:]):
        direct = evalrs.evaluate_binary_scores(scores, labels, metrics)
        state = evalrs.BinaryRankingEvaluator(metrics)
        state.update(scores, labels)
        expected_subset = {name: expected[name] for name in metrics}
        assert direct == pytest.approx(expected_subset, nan_ok=True)
        assert state.compute() == pytest.approx(expected_subset, nan_ok=True)


def test_stream_and_cross_plan_merges_keep_global_ties():
    scores = [3.0, 5.0, 4.0, 3.0, 5.0, 3.0, -0.0, 0.0, 4.0]
    labels = [1, 0, 0, 0, 1, 1, 0, 1, 1]
    expected = evalrs.evaluate_binary_scores(scores, labels, METRICS)
    receiver = evalrs.BinaryRankingEvaluator(METRICS)
    receiver.update(scores[:3], labels[:3])
    previous = receiver.compute()
    assert receiver.compute() == previous
    source = evalrs.BinaryRankingEvaluator(["average_precision"])
    source.update(scores[3:7], labels[3:7])
    source_previous = source.compute()
    receiver.merge(source)
    receiver.update(scores[7:], labels[7:])
    assert receiver.compute() == expected
    assert source.compute() == source_previous

    alternate = evalrs.BinaryRankingEvaluator(METRICS)
    alternate.update(scores[7:], labels[7:])
    alternate.merge(source)
    alternate.update(scores[:3], labels[:3])
    assert alternate.compute() == expected
    with pytest.raises(ValueError, match="into itself"):
        receiver.merge(receiver)
    assert receiver.compute() == expected


@pytest.mark.parametrize("metrics", [[], ["roc_auc", "roc_auc"], ["pr_auc"]])
def test_invalid_metric_plan(metrics):
    with pytest.raises(ValueError):
        evalrs.evaluate_binary_scores([1, 2], [0, 1], metrics)
    with pytest.raises(ValueError):
        evalrs.BinaryRankingEvaluator(metrics)


@pytest.mark.parametrize(
    ("scores", "labels", "exception"),
    [
        ([0, math.nan], [1, 0], ValueError),
        ([0, math.inf], [1, 0], ValueError),
        ([0, -math.inf], [1, 0], ValueError),
        ([0, True], [1, 0], TypeError),
        ([0, 2j], [1, 0], TypeError),
        ([0, 2**53 + 1], [1, 0], ValueError),
        ([0, 1], [1, 2], ValueError),
        ([0, 1], [1, -1], OverflowError),
        ([0, 1], [1, False], TypeError),
        ([0, 1], [1, 0.0], TypeError),
        ([0, 1], [1], ValueError),
    ],
)
def test_invalid_update_preserves_global_state(scores, labels, exception):
    state = evalrs.BinaryRankingEvaluator(METRICS)
    state.update([3.0, 2.0], [1, 0])
    before = state.compute()
    with pytest.raises(exception):
        state.update(scores, labels)
    assert state.compute() == before
    state.update([-0.0], [1])
    assert state.compute() == evalrs.evaluate_binary_scores([3, 2, 0], [1, 0, 1], METRICS)


@requires_numpy
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("label_type", [np.int32, np.int64])
def test_array_widths_and_noncontiguous_layouts(dtype, label_type):
    scores = np.array([3.0, -3.0, 2.0, -2.0, -0.0, 0.0, 2.0, 2.0], dtype=dtype)
    refs = np.array([0, 0, 1, 1, 0, 1, 0, 0], dtype=label_type)
    scores_view, refs_view = scores[::-2], refs[::-2]
    base = evalrs.evaluate_binary_scores(scores_view.tolist(), refs_view.tolist(), METRICS)
    assert evalrs.evaluate_binary_scores(scores_view, refs_view, METRICS) == base
    assert evalrs.evaluate_binary_scores(scores_view.astype(np.float64), refs_view, METRICS) == base

    unaligned = np.ndarray(scores_view.shape, dtype=dtype, buffer=bytearray(scores_view.nbytes + 1), offset=1)
    unaligned[:] = scores_view
    assert not unaligned.flags.aligned
    unaligned.flags.writeable = False
    state = evalrs.BinaryRankingEvaluator(METRICS)
    state.update(unaligned[:2], refs_view[:2])
    state.update(unaligned[2:], refs_view[2:].tolist())
    assert state.compute() == base


@requires_numpy
def test_invalid_array_shapes_dtypes_and_labels():
    for bad_scores in (
        np.array([1.0, 0.0], dtype=np.float16),
        np.array([1.0, 0.0], dtype=np.int64),
        np.array([1.0, 0.0], dtype=np.complex64),
        np.array([1.0, 0.0], dtype=">f8" if sys.byteorder == "little" else "<f8"),
    ):
        with pytest.raises(TypeError, match="float32 or float64"):
            evalrs.evaluate_binary_scores(bad_scores, [1, 0], METRICS)

    with pytest.raises(ValueError, match="rank 1"):
        evalrs.evaluate_binary_scores(np.array([[1.0], [0.0]]), [1, 0], METRICS)
    with pytest.raises(ValueError):
        evalrs.evaluate_binary_scores([1, 0], np.array([[1], [0]], dtype=np.int32), METRICS)
    with pytest.raises(ValueError, match="binary class ID"):
        evalrs.evaluate_binary_scores([1, 0], np.array([1, -1], dtype=np.int64), METRICS)
    with pytest.raises(TypeError):
        evalrs.evaluate_binary_scores([1, 0], np.array([1, 0], dtype=np.uint64), METRICS)


@pytest.mark.skipif(NUMPY_SUPPORTED, reason="requires an unsupported NumPy runtime")
def test_numpy_gate_keeps_sequence_ranking_available():
    with pytest.raises(TypeError, match="standard GIL-enabled CPython"):
        evalrs.evaluate_binary_scores(np.array([1.0, 0.0]), [1, 0], METRICS)
    with pytest.raises(TypeError, match="standard GIL-enabled CPython"):
        evalrs.evaluate_binary_scores([1.0, 0.0], np.array([1, 0], dtype=np.int32), METRICS)
    assert evalrs.evaluate_binary_scores([1.0, 0.0], [1, 0], METRICS) == {
        "roc_auc": 1.0,
        "average_precision": 1.0,
    }
