"""Contract checks for representation-independent probability normalization."""

import math
import sys
import sysconfig

import numpy as np
import pytest

import evalrs

DEFAULT_ATOL = 2.0**-20
STRICT_ATOL = 2.0**-49
METRICS = ("log_loss", "brier_score", "ece", "top_k_accuracy_1")
NUMPY_SUPPORTED = (
    sys.implementation.name == "cpython" and not sysconfig.get_config_var("Py_GIL_DISABLED")
)


@pytest.mark.skipif(not NUMPY_SUPPORTED, reason="NumPy adapter requires GIL-enabled CPython")
@pytest.mark.parametrize("classes", [2, 7, 512, 4096])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_softmax_scores_follow_values_across_representations(classes, dtype):
    rng = np.random.default_rng(5150 + classes)
    logits = rng.normal(size=(8, classes)).astype(dtype)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities = weights / weights.sum(axis=1, keepdims=True)
    references = rng.integers(classes, size=len(probabilities), dtype=np.int32)
    expected = evalrs.evaluate_probabilities(
        probabilities, references, METRICS, num_classes=classes
    )

    widened = probabilities.astype(np.float64)
    lists = probabilities.tolist()
    for equivalent in (widened, lists):
        assert evalrs.evaluate_probabilities(
            equivalent, references.tolist(), METRICS, num_classes=classes
        ) == expected

    evaluator = evalrs.ProbabilityEvaluator(METRICS, num_classes=classes)
    evaluator.update(probabilities[:2], references[:2])
    evaluator.update(lists[2:5], references[2:5].tolist())
    evaluator.update(widened[5:], references[5:])
    assert evaluator.compute() == pytest.approx(expected)


@pytest.mark.skipif(not NUMPY_SUPPORTED, reason="NumPy adapter requires GIL-enabled CPython")
def test_width_conversion_preserves_explicit_acceptance_and_rejection():
    accepted = np.array([[1.0, DEFAULT_ATOL]], dtype=np.float32)
    rejected = np.array(
        [[1.0, np.nextafter(np.float32(DEFAULT_ATOL), np.float32(math.inf))]],
        dtype=np.float32,
    )
    kwargs = {"num_classes": 2, "normalization_atol": DEFAULT_ATOL}
    for equivalent in (accepted, accepted.astype(np.float64), accepted.tolist()):
        assert evalrs.evaluate_probabilities(equivalent, [0], METRICS, **kwargs)["log_loss"] == 0.0
        with pytest.raises(ValueError, match="row 0 sums"):
            evalrs.evaluate_probabilities(
                equivalent, [0], METRICS, num_classes=2, normalization_atol=STRICT_ATOL
            )
    for equivalent in (rejected, rejected.astype(np.float64), rejected.tolist()):
        with pytest.raises(ValueError, match="row 0 sums"):
            evalrs.evaluate_probabilities(equivalent, [0], METRICS, **kwargs)


@pytest.mark.parametrize("tolerance", [DEFAULT_ATOL, 2.0**-10, 2.0**-49])
def test_inclusive_mass_bounds(tolerance):
    lower = 1.0 - tolerance
    kwargs = {"num_classes": 2, "normalization_atol": tolerance}
    for row in ([1.0, tolerance], [lower, 0.0], [1.0, 0.0], [0.0, 1.0]):
        evalrs.evaluate_probabilities([row], [0], METRICS, **kwargs)
    for row in (
        [1.0, math.nextafter(tolerance, math.inf)],
        [math.nextafter(lower, 0.0), 0.0],
    ):
        with pytest.raises(ValueError, match="row 0 sums"):
            evalrs.evaluate_probabilities([row], [0], METRICS, **kwargs)


def test_default_accepts_its_exact_boundary():
    for row in ([1.0, DEFAULT_ATOL], [1.0 - DEFAULT_ATOL, 0.0]):
        assert evalrs.evaluate_probabilities([row], [0], METRICS, num_classes=2) == (
            evalrs.evaluate_probabilities(
                [row], [0], METRICS, num_classes=2, normalization_atol=DEFAULT_ATOL
            )
        )
    with pytest.raises(ValueError, match="row 0 sums"):
        evalrs.evaluate_probabilities(
            [[1.0, math.nextafter(DEFAULT_ATOL, math.inf)]], [0], METRICS, num_classes=2
        )


@pytest.mark.parametrize("invalid", [-1.0, math.nan, math.inf, -math.inf, 1.0, 2.0])
def test_invalid_normalization_atol(invalid):
    kwargs = {"num_classes": 2, "normalization_atol": invalid}
    with pytest.raises(ValueError, match=r"normalization_atol.*finite.*\[0, 1\)"):
        evalrs.ProbabilityEvaluator(METRICS, **kwargs)
    with pytest.raises(ValueError, match="normalization_atol"):
        evalrs.evaluate_probabilities([], [], METRICS, **kwargs)


def test_looser_tolerance_scores_rows_as_supplied_and_checks_ranges():
    kwargs = {"num_classes": 2, "normalization_atol": 0.125}
    result = evalrs.evaluate_probabilities([[0.75, 0.375]], [0], METRICS, **kwargs)
    assert result == pytest.approx(
        {
            "log_loss": -math.log(0.75),
            "brier_score": (0.75 - 1.0) ** 2 + 0.375**2,
            "ece": 0.25,
            "top_k_accuracy_1": 1.0,
        }
    )
    for invalid in [math.nan, math.inf, -math.inf, -0.01, 1.01]:
        with pytest.raises(ValueError, match="finite probability in"):
            evalrs.evaluate_probabilities(
                [[invalid, 1.0]], [0], METRICS, num_classes=2, normalization_atol=0.99
            )
    with pytest.raises(ValueError, match="row 0 sums"):
        evalrs.evaluate_probabilities(
            [[0, 0]], [0], METRICS, num_classes=2, normalization_atol=math.nextafter(1.0, 0.0)
        )


def test_rejected_normalization_update_and_merge_leave_state_intact():
    kwargs = {"num_classes": 2, "normalization_atol": 0.0}
    receiver = evalrs.ProbabilityEvaluator(METRICS, **kwargs)
    receiver.update([[0.75, 0.25]], [0])
    before = receiver.compute()
    with pytest.raises(ValueError, match="row 1 sums"):
        receiver.update([[0.25, 0.75], [1.0, 2.0**-52]], [1, 0])
    assert receiver.compute() == before

    different = evalrs.ProbabilityEvaluator(METRICS, num_classes=2, normalization_atol=0.125)
    different.update([[0.75, 0.375]], [0])
    source_before = different.compute()
    with pytest.raises(ValueError, match="different normalization_atol"):
        receiver.merge(different)
    assert receiver.compute() == before
    assert different.compute() == source_before

    same = evalrs.ProbabilityEvaluator(METRICS[::-1], num_classes=2, normalization_atol=-0.0)
    same.update([[0.25, 0.75]], [1])
    receiver.merge(same)
    assert receiver.compute() == evalrs.evaluate_probabilities(
        [[0.75, 0.25], [0.25, 0.75]], [0, 1], METRICS, **kwargs
    )
