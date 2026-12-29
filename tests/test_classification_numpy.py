import sys
import sysconfig

import numpy as np
import pytest

import evalrs


pytestmark = pytest.mark.skipif(
    sys.implementation.name != "cpython" or sysconfig.get_config_var("Py_GIL_DISABLED"),
    reason="the multiclass NumPy adapter requires a standard GIL-enabled CPython build",
)

PREDICTIONS = [0, 0, 2, 1]
REFERENCES = [0, 1, 2, 2]
METRICS = (
    "f1_macro",
    "accuracy",
    "mcc",
    "cohen_kappa",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
)


def _scores(predictions, references):
    return evalrs.evaluate(
        predictions=predictions, references=references, metrics=METRICS, num_classes=3
    )


def _assert_parity(predictions, references):
    expected = _scores(PREDICTIONS, tuple(REFERENCES))
    one_shot = _scores(predictions, references)
    assert tuple(one_shot) == METRICS
    assert one_shot == pytest.approx(expected)

    match_metrics = ("recall_weighted", "accuracy")
    match_scores = evalrs.evaluate(predictions, references, match_metrics, num_classes=3)
    assert tuple(match_scores) == match_metrics
    assert match_scores == {name: one_shot[name] for name in match_metrics}

    for metrics in [(name,) for name in METRICS] + [("cohen_kappa", "accuracy", "mcc")]:
        scores = evalrs.evaluate(predictions, references, metrics, num_classes=3)
        assert tuple(scores) == metrics
        assert scores == {name: one_shot[name] for name in metrics}

    evaluator = evalrs.Evaluator(metrics=METRICS, num_classes=3)
    evaluator.update(predictions=predictions[:2], references=references[:2])
    evaluator.update(predictions=predictions[2:], references=references[2:])
    assert evaluator.compute() == pytest.approx(expected)


@pytest.mark.parametrize(
    ("prediction_type", "reference_type"),
    [
        (np.int32, np.int32),
        (np.int64, np.int64),
        (np.int32, np.int64),
        (np.int64, np.int32),
        (np.int32, tuple),
        (np.int64, list),
        (tuple, np.int32),
        (list, np.int64),
    ],
)
def test_native_dtypes_and_sequence_mixtures(prediction_type, reference_type):
    def convert(labels, container):
        if container in (list, tuple):
            return container(labels)
        return np.array(labels, dtype=container)

    _assert_parity(convert(PREDICTIONS, prediction_type), convert(REFERENCES, reference_type))


def test_read_only_and_overlapping_array_views():
    storage = np.array([0, 0, 2, 1, 2], dtype=np.int64)
    predictions = storage[:4]
    references = storage[1:]
    references.flags.writeable = False
    assert np.shares_memory(predictions, references)
    assert predictions.flags.writeable and not references.flags.writeable
    expected = _scores(predictions.tolist(), tuple(references.tolist()))
    assert _scores(predictions, references) == pytest.approx(expected)
    np.testing.assert_array_equal(storage, [0, 0, 2, 1, 2])


def _strided(values, dtype):
    storage = np.full(2 * len(values), -1, dtype=dtype)
    strided = storage[::2]
    strided[:] = values
    assert not strided.flags.c_contiguous
    return strided


def _reversed(values, dtype):
    reversed_view = np.array(values[::-1], dtype=dtype)[::-1]
    assert reversed_view.strides[0] < 0
    assert not reversed_view.flags.c_contiguous
    return reversed_view


def _misaligned(values, dtype):
    dtype = np.dtype(dtype)
    buffer = bytearray(len(values) * dtype.itemsize + 1)
    array = np.ndarray(len(values), dtype=dtype, buffer=buffer, offset=1)
    array[:] = values
    assert array.flags.c_contiguous
    assert not array.flags.aligned
    assert array.ctypes.data % dtype.alignment != 0
    return array


@pytest.mark.parametrize("layout", [_strided, _reversed, _misaligned])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_copy_layouts_in_both_input_positions(layout, dtype):
    _assert_parity(layout(PREDICTIONS, dtype), np.array(REFERENCES, dtype=np.int64))
    _assert_parity(np.array(PREDICTIONS, dtype=np.int32), layout(REFERENCES, dtype))


def test_zero_stride_broadcast_in_logical_order():
    predictions = np.broadcast_to(np.array([1], dtype=np.int32), (4,))
    assert predictions.strides == (0,)
    assert _scores(predictions, REFERENCES) == pytest.approx(_scores([1] * 4, REFERENCES))


def test_empty_arrays_including_misaligned_storage():
    predictions = np.ndarray(0, dtype=np.int32, buffer=bytearray(4), offset=1)
    assert predictions.ctypes.data % np.dtype(np.int32).alignment != 0
    assert _scores(predictions, np.array([], dtype=np.int64)) == dict.fromkeys(METRICS, 0.0)
    assert evalrs.evaluate(predictions, (), ["recall_weighted"], num_classes=3) == {
        "recall_weighted": 0.0
    }
    evaluator = evalrs.Evaluator(metrics=METRICS, num_classes=3)
    assert evaluator.update(predictions=predictions, references=()) is None
    assert evaluator.compute() == dict.fromkeys(METRICS, 0.0)


def test_match_only_path_reports_invalid_labels_in_validation_order():
    predictions = np.array([0, 3], dtype=np.int32)
    references = np.array([-1, 0], dtype=np.int64)
    with pytest.raises(ValueError, match=r"predictions\[1\].*0\.\.3"):
        evalrs.evaluate(predictions, references, ["accuracy"], num_classes=3)
    with pytest.raises(ValueError, match=r"references\[0\].*0\.\.3"):
        evalrs.evaluate([0, 1], references, ["recall_weighted"], num_classes=3)


@pytest.mark.skipif(sys.maxsize <= 2**32, reason="requires a 64-bit class space")
def test_match_only_path_compares_mixed_integer_widths_without_truncating():
    predictions = np.array([0, 2**31 - 1], dtype=np.int32)
    references = np.array([2**32, 2**31 - 1], dtype=np.int64)
    assert evalrs.evaluate(predictions, references, ["accuracy"], num_classes=2**32 + 1) == {
        "accuracy": 0.5
    }


@pytest.mark.parametrize("dtype", [np.bool_, np.float64, np.uint32, np.int16, object, "U2"])
def test_unsupported_array_dtypes(dtype):
    with pytest.raises(TypeError, match="native-endian int32 or int64"):
        _scores(PREDICTIONS, np.array(REFERENCES, dtype=dtype))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_non_native_byte_order_is_rejected(dtype):
    swapped = np.array(PREDICTIONS, dtype=np.dtype(dtype).newbyteorder("S"))
    assert not swapped.dtype.isnative
    with pytest.raises(TypeError, match="native-endian"):
        _scores(swapped, REFERENCES)


@pytest.mark.parametrize("shape", [(), (2, 2), (1, 1, 1)])
def test_invalid_array_rank(shape):
    with pytest.raises(ValueError, match="one-dimensional"):
        _scores(np.zeros(shape, dtype=np.int32), REFERENCES)


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        (np.array([0, -1], dtype=np.int32), ValueError),
        (np.array([0, -1], dtype=np.int64), ValueError),
        (np.array([0, 3], dtype=np.int32), ValueError),
        (_misaligned([0, 2**32], np.int64), ValueError),
        (np.array([0], dtype=np.int64), ValueError),
        (np.array([0.0, 1.0], dtype=np.float64), TypeError),
        (np.array([[0, 1]], dtype=np.int32), ValueError),
    ],
)
def test_rejected_array_update_preserves_state(bad, error):
    evaluator = evalrs.Evaluator(metrics=METRICS, num_classes=3)
    evaluator.update(predictions=[1], references=[1])
    initial = evaluator.compute()
    with pytest.raises(error):
        evaluator.update(predictions=np.array([0, 1], dtype=np.int32), references=bad)
    assert evaluator.compute() == initial
    assert evaluator.update(predictions=[0], references=np.array([1], dtype=np.int64)) is None
    assert evaluator.compute()["accuracy"] == 0.5


def test_strided_subclass_copy_uses_ndarray_storage():
    class ArrayWithCallbacks(np.ndarray):
        def copy(self, *args, **kwargs):
            raise AssertionError("Python copy override was called")

        def __array_finalize__(self, source):
            if isinstance(source, ArrayWithCallbacks):
                raise AssertionError("copy preserved and called the ndarray subclass")

    predictions = _strided(PREDICTIONS, np.int64).view(ArrayWithCallbacks)
    assert _scores(predictions, REFERENCES) == pytest.approx(_scores(PREDICTIONS, REFERENCES))
