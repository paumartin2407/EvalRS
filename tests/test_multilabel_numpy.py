import sys
import sysconfig

import numpy as np
import pytest

import evalrs


METRICS = (
    "f1_macro",
    "subset_accuracy",
    "hamming_loss",
    "f1_micro",
    "f1_samples",
    "jaccard_samples",
)
PREDICTIONS = ([2, 0], [], [1, 0])
REFERENCES = ([2], [], [0, 1])
FLAT = ([2, 0, 1, 0], [0, 2, 2, 4], [2, 0, 1], [0, 1, 1, 3])
NUMPY_SUPPORTED = (
    sys.implementation.name == "cpython" and not sysconfig.get_config_var("Py_GIL_DISABLED")
)
requires_numpy_inputs = pytest.mark.skipif(
    not NUMPY_SUPPORTED, reason="NumPy inputs require standard GIL-enabled CPython"
)


def _evaluate(*inputs):
    return evalrs.evaluate_multilabel_sparse(*inputs, METRICS, num_classes=4)


def _layout(values, dtype, layout):
    if layout == "strided":
        raw = np.empty(2 * len(values), dtype=dtype)
        array = raw[::2]
    elif layout == "unaligned":
        buffer = bytearray(len(values) * np.dtype(dtype).itemsize + 1)
        array = np.ndarray(len(values), dtype=dtype, buffer=buffer, offset=1)
    else:
        array = np.empty(len(values), dtype=dtype)
        if layout == "reversed":
            array = array[::-1]
    array[:] = values
    return array


@requires_numpy_inputs
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("layout", ["direct", "strided", "unaligned", "reversed"])
def test_array_layouts_match_nested_and_sequence_inputs(dtype, layout):
    inputs = [_layout(values, dtype, layout) for values in FLAT]
    inputs[2].flags.writeable = False
    expected = evalrs.evaluate_multilabel(PREDICTIONS, REFERENCES, METRICS, num_classes=4)
    assert _evaluate(*inputs) == pytest.approx(expected)
    assert _evaluate(inputs[0], tuple(FLAT[1]), FLAT[2], inputs[3]) == pytest.approx(expected)
    assert tuple(_evaluate(*inputs)) == METRICS


@requires_numpy_inputs
def test_update_and_cross_plan_merge_with_mixed_array_widths():
    expected = _evaluate(*FLAT)
    evaluator = evalrs.MultilabelEvaluator(METRICS, num_classes=4)
    source = evalrs.MultilabelEvaluator(["subset_accuracy"], num_classes=4)
    evaluator.update_sparse(
        np.array([2, 0], dtype=np.int32),
        np.array([0, 2], dtype=np.int64),
        (2,),
        np.array([0, 1], dtype=np.int32),
    )
    source.update_sparse(
        np.array([1, 0], dtype=np.int64),
        np.array([0, 0, 2], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        [0, 0, 2],
    )
    evaluator.merge(source)
    assert evaluator.compute() == pytest.approx(expected)
    assert source.compute() == {"subset_accuracy": 1.0}


@requires_numpy_inputs
@pytest.mark.parametrize(
    ("position", "bad", "error", "match"),
    [
        (0, np.array([2, 0, -1, 0], dtype=np.int32), ValueError, r"prediction_indices\[2\]"),
        (0, np.array([2, 0, 2**40, 0], dtype=np.int64), ValueError, "outside|native index"),
        (0, np.array([2, 0, 1, 1], dtype=np.int64), ValueError, "row 2 repeats label 1"),
        (1, np.array([0, -1, 2, 4], dtype=np.int64), ValueError, r"prediction_offsets\[1\]"),
        (1, np.array([1, 2, 2, 4], dtype=np.int32), ValueError, "offsets must start"),
        (1, np.array([0, 3, 2, 4], dtype=np.int32), ValueError, "offsets must start"),
        (1, np.array([0, 2, 2, 3], dtype=np.int32), ValueError, "offsets must start"),
        (3, np.array([0, 1, 3], dtype=np.int64), ValueError, "prediction rows and.*reference rows"),
        (2, np.array([[2, 0, 1]], dtype=np.int32), ValueError, "one-dimensional"),
        (2, np.array([2, 0, 1], dtype=np.uint32), TypeError, "native-endian"),
        (
            3,
            np.array([0, 1, 1, 3], dtype=np.dtype(np.int64).newbyteorder("S")),
            TypeError,
            "native-endian",
        ),
    ],
)
def test_invalid_array_update_is_atomic(position, bad, error, match):
    evaluator = evalrs.MultilabelEvaluator(METRICS, num_classes=4)
    evaluator.update([[3]], [[0]])
    expected = evaluator.compute()
    inputs = [np.array(values, dtype=np.int64) for values in FLAT]
    inputs[position] = bad
    with pytest.raises(error, match=match):
        evaluator.update_sparse(*inputs)
    assert evaluator.compute() == expected
    evaluator.update_sparse(*FLAT)
    assert evaluator.compute() == pytest.approx(
        evalrs.evaluate_multilabel(([3], *PREDICTIONS), ([0], *REFERENCES), METRICS, num_classes=4)
    )


@requires_numpy_inputs
def test_empty_arrays_and_overlapping_readonly_arrays():
    empty = np.array([], dtype=np.int32)
    offsets = np.array([0], dtype=np.int32)
    assert _evaluate(empty, offsets, empty, offsets) == dict.fromkeys(METRICS, 0.0)

    offsets = np.broadcast_to(np.array([0], dtype=np.int64), (3,))
    scores = _evaluate(empty, offsets, empty, offsets)
    assert scores == dict.fromkeys(METRICS, 0.0) | {"subset_accuracy": 1.0}


@requires_numpy_inputs
def test_scipy_csr_structural_arrays_match_independent_metrics():
    sparse = pytest.importorskip("scipy.sparse")
    sklearn = pytest.importorskip("sklearn.metrics")
    prediction_indices, prediction_offsets, reference_indices, reference_offsets = FLAT

    def csr(indices, offsets):
        return sparse.csr_matrix((np.ones(len(indices)), indices, offsets), shape=(3, 4))

    prediction = csr(prediction_indices, prediction_offsets)
    reference = csr(reference_indices, reference_offsets)
    scores = _evaluate(prediction.indices, prediction.indptr, reference.indices, reference.indptr)
    assert scores == pytest.approx(
        {
            "f1_macro": sklearn.f1_score(reference, prediction, average="macro", zero_division=0),
            "subset_accuracy": sklearn.accuracy_score(reference, prediction),
            "hamming_loss": sklearn.hamming_loss(reference, prediction),
            "f1_micro": sklearn.f1_score(reference, prediction, average="micro", zero_division=0),
            "f1_samples": sklearn.f1_score(reference, prediction, average="samples", zero_division=0),
            "jaccard_samples": sklearn.jaccard_score(
                reference, prediction, average="samples", zero_division=0
            ),
        }
    )
    prediction.data[0] = 0
    scores_with_stored_zero = _evaluate(
        prediction.indices, prediction.indptr, reference.indices, reference.indptr
    )
    assert scores_with_stored_zero == scores


@pytest.mark.skipif(NUMPY_SUPPORTED, reason="tests the unsupported NumPy runtime contract")
def test_array_inputs_are_rejected_on_unsupported_python():
    with pytest.raises(TypeError, match="standard GIL-enabled CPython"):
        _evaluate(np.array([], dtype=np.int32), [0], [], [0])
    assert _evaluate([], [0], [], [0]) == dict.fromkeys(METRICS, 0.0)
