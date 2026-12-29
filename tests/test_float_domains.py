import inspect
import math
import sys
import sysconfig

import numpy as np
import pytest

import evalrs


NUMPY_SUPPORTED = (
    sys.implementation.name == "cpython" and not sysconfig.get_config_var("Py_GIL_DISABLED")
)
requires_numpy_adapter = pytest.mark.skipif(
    not NUMPY_SUPPORTED, reason="NumPy inputs require standard GIL-enabled CPython"
)
PROBABILITY = ("top_k_accuracy_2", "log_loss", "brier_score", "ece", "top_k_accuracy_1")


@pytest.mark.parametrize(
    ("name", "signature"),
    [
        (
            "evaluate_probabilities",
            "(probabilities, references, metrics, *, num_classes, calibration_bins=15, "
            "normalization_atol=9.5367431640625e-07)",
        ),
        (
            "ProbabilityEvaluator",
            "(metrics, *, num_classes, calibration_bins=15, normalization_atol=9.5367431640625e-07)",
        ),
        ("ProbabilityEvaluator.update", "(self, /, probabilities, references)"),
        ("ProbabilityEvaluator.compute", "(self, /)"),
        ("ProbabilityEvaluator.merge", "(self, /, other)"),
    ],
)
def test_signature_and_docstring(name, signature):
    member = evalrs
    for part in name.split("."):
        member = getattr(member, part)
    assert str(inspect.signature(member)) == signature
    assert inspect.getdoc(member)


def test_probability_sequence_merge_and_result_order():
    probabilities = [(1, 0, 0), [0.125, 0.4375, 0.4375], [0, 1, 0]]
    references = (0, 1, 2)
    kwargs = {"num_classes": 3, "calibration_bins": 2}
    one_shot = evalrs.evaluate_probabilities(probabilities, references, PROBABILITY, **kwargs)
    assert tuple(one_shot) == PROBABILITY
    assert one_shot == pytest.approx(
        {
            "top_k_accuracy_2": 1.0,
            "log_loss": -math.log(0.4375 * np.finfo(np.float64).eps) / 3,
            "brier_score": (0.125**2 + 0.5625**2 + 0.4375**2 + 2.0) / 3,
            "ece": 0.4375 / 3 + 1 / 3,
            "top_k_accuracy_1": 1 / 3,
        }
    )
    receiver = evalrs.ProbabilityEvaluator(PROBABILITY, **kwargs)
    source = evalrs.ProbabilityEvaluator(PROBABILITY[::-1], **kwargs)
    receiver.update(tuple(probabilities[:2]), references[:2])
    source.update(probabilities[2:], references[2:])
    before = source.compute()
    receiver.merge(source)
    assert receiver.compute() == pytest.approx(one_shot)
    assert source.compute() == before
    incompatible = [
        evalrs.ProbabilityEvaluator(PROBABILITY, num_classes=4, calibration_bins=2),
        evalrs.ProbabilityEvaluator(PROBABILITY, num_classes=3, calibration_bins=3),
        evalrs.ProbabilityEvaluator(PROBABILITY[:-1], **kwargs),
        receiver,
    ]
    for other in incompatible:
        with pytest.raises(ValueError):
            receiver.merge(other)
        assert receiver.compute() == pytest.approx(one_shot)


@pytest.mark.parametrize(
    ("probabilities", "references", "error"),
    [
        ([[1, 0], [0.25, 0.5]], [0, 0], ValueError),
        ([[1, 0], [-0.5, 1.5]], [0, 0], ValueError),
        ([[1, 0], [float("inf"), 0]], [0, 0], ValueError),
        ([[1, 0], [float("nan"), 0]], [0, 0], ValueError),
        ([[1, 0], [0.5]], [0, 0], ValueError),
        ([[1, 0], [True, 0]], [0, 0], TypeError),
        ([[1, 0], [0.5, 0.5]], [0, 2], ValueError),
        ([[1, 0]], [0, 0], ValueError),
        ([[1, 0]], [True], TypeError),
        ([[1, 0]], [0.0], TypeError),
        ([1, 0], [0], TypeError),
    ],
)
def test_failed_probability_update_is_atomic(probabilities, references, error):
    evaluator = evalrs.ProbabilityEvaluator(PROBABILITY, num_classes=2)
    evaluator.update([[0, 1]], [1])
    before = evaluator.compute()
    with pytest.raises(error):
        evaluator.update(probabilities, references)
    assert evaluator.compute() == before


def test_empty_sequences_return_nan():
    probabilities = evalrs.evaluate_probabilities((), [], PROBABILITY, num_classes=2)
    assert all(map(math.isnan, probabilities.values()))


def _layout(values, dtype, style):
    values = np.asarray(values, dtype=dtype)
    if style == "strided":
        backing = np.empty((*values.shape[:-1], 2 * values.shape[-1]), dtype=dtype)
        view = backing[..., ::2]
    elif style == "reversed":
        backing = np.empty_like(values)
        view = backing[::-1]
    elif style == "fortran":
        return np.asfortranarray(values)
    elif style == "unaligned":
        view = np.ndarray(values.shape, dtype=dtype, buffer=bytearray(values.nbytes + 1), offset=1)
        assert not view.flags.aligned
    else:
        return values
    view[...] = values
    return view


@requires_numpy_adapter
@pytest.mark.parametrize("layout", ["contiguous", "strided", "reversed", "fortran", "unaligned"])
@pytest.mark.parametrize("probability_dtype", [np.float32, np.float64])
def test_typed_probability_matrix(layout, probability_dtype):
    matrix = _layout(
        [[0.5, 0.375, 0.125], [0, 0.25, 0.75], [0.25, 0.25, 0.5]],
        probability_dtype,
        layout,
    )
    labels = _layout([0, 2, 1], np.int32, layout)
    kwargs = {"num_classes": 3, "calibration_bins": 4}
    matrix.flags.writeable = False
    expected = evalrs.evaluate_probabilities(matrix.tolist(), labels.tolist(), PROBABILITY, **kwargs)
    one_shot = evalrs.evaluate_probabilities(matrix, labels, PROBABILITY, **kwargs)
    assert one_shot == pytest.approx(expected)
    evaluator = evalrs.ProbabilityEvaluator(PROBABILITY, **kwargs)
    evaluator.update(matrix[:1], labels[:1].tolist())
    evaluator.update(matrix[1:].tolist(), labels[1:].astype(np.int64))
    assert evaluator.compute() == pytest.approx(expected)


@requires_numpy_adapter
@pytest.mark.parametrize("dtype", [np.float16, np.int32, np.complex64, np.bool_, object, ">f4" if sys.byteorder == "little" else "<f4"])
def test_invalid_float_array_dtypes(dtype):
    with pytest.raises(TypeError, match="native-endian float32 or float64"):
        evalrs.evaluate_probabilities(
            np.array([[1, 0]], dtype=dtype), [0], PROBABILITY, num_classes=2
        )


@requires_numpy_adapter
def test_numpy_rank_columns_and_empty_matrix_shape():
    with pytest.raises(ValueError, match="rank 2"):
        evalrs.evaluate_probabilities(np.ones(1), [0], ("log_loss",), num_classes=2)
    with pytest.raises(ValueError, match="2 columns"):
        evalrs.evaluate_probabilities(np.empty((0, 3)), [], PROBABILITY, num_classes=2)
    empty = evalrs.evaluate_probabilities(
        np.empty((0, 2), dtype=np.float32), np.empty(0, dtype=np.int64), PROBABILITY, num_classes=2
    )
    assert all(map(math.isnan, empty.values()))


@requires_numpy_adapter
def test_probability_row_tolerance_survives_widening():
    matrix = np.array([[0.1, 0.9]], dtype=np.float32)
    args = (np.array([1], dtype=np.int64), ("log_loss",))
    expected = {"log_loss": -math.log(float(matrix[0, 1]))}
    for equivalent in (matrix, matrix.astype(np.float64), matrix.tolist()):
        assert evalrs.evaluate_probabilities(equivalent, *args, num_classes=2) == pytest.approx(
            expected
        )


@pytest.mark.skipif(NUMPY_SUPPORTED, reason="requires a runtime with unsupported NumPy borrowing")
def test_numpy_gate_preserves_sequence_paths():
    with pytest.raises(TypeError, match="standard GIL-enabled CPython"):
        evalrs.evaluate_probabilities(np.array([[0.0, 1.0]]), [1], ("log_loss",), num_classes=2)
    with pytest.raises(TypeError, match="standard GIL-enabled CPython"):
        evalrs.evaluate_probabilities([[0.0, 1.0]], np.array([1]), ("log_loss",), num_classes=2)
    assert evalrs.evaluate_probabilities([[0.0, 1.0]], [1], ("log_loss",), num_classes=2) == {
        "log_loss": 0.0
    }
