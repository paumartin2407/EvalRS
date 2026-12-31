"""Compare regression with exact arithmetic on the represented input values."""

import math
import random
import sys
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

import evalrs

METRICS = ("mae", "mse", "rmse", "r2", "explained_variance", "mean_error")


def exact_scores(predictions, references):
    n = len(references)
    if not n:
        return dict.fromkeys(METRICS, math.nan)

    reference = list(map(Fraction, references))
    # Binary64 subtraction precedes accumulation in EvalRS. Convert the
    # represented residual to a rational before doing any reduction.
    error = [Fraction(p - y) for p, y in zip(predictions, references, strict=True)]
    mean_error = sum(error) / n
    mean_reference = sum(reference) / n
    sse = sum(e**2 for e in error)
    reference_m2 = sum((y - mean_reference) ** 2 for y in reference)
    residual_m2 = sum((e - mean_error) ** 2 for e in error)

    def variance_score(numerator):
        if not reference_m2:
            return float(not numerator)
        return 1 - numerator / reference_m2

    mse = sse / n
    with localcontext() as context:
        context.prec = 100
        rmse = (Decimal(mse.numerator) / Decimal(mse.denominator)).sqrt()
    return dict(
        mae=sum(map(abs, error)) / n,
        mse=mse,
        rmse=rmse,
        r2=variance_score(sse) if n > 1 else math.nan,
        explained_variance=variance_score(residual_m2),
        mean_error=mean_error,
    )


def assert_scores(actual, exact):
    assert tuple(actual) == METRICS
    for metric, value in actual.items():
        expected = float(exact[metric])
        if math.isnan(expected):
            assert math.isnan(value), (metric, value)
        else:
            # The subtraction from 1 is ill-conditioned near a zero score.
            # Bound its absolute error separately from the other metrics.
            scale = expected
            if metric in {"r2", "explained_variance"}:
                scale = max(1.0, abs(expected))
            assert abs(value - expected) <= 64 * math.ulp(scale), (metric, value, expected)


def check_groupings(predictions, references, seed):
    expected = exact_scores(predictions, references)
    assert_scores(evalrs.evaluate_regression(predictions, references, METRICS), expected)

    rng = random.Random(seed)
    streamed = evalrs.RegressionEvaluator(METRICS)
    shards = []
    start = 0
    while start < len(references):
        end = start + rng.randrange(1, 38)
        p, y = predictions[start:end], references[start:end]
        streamed.update(p, y)
        shard = evalrs.RegressionEvaluator(["mean_error"])
        shard.update(p, y)
        shards.append(shard)
        start = end
    assert_scores(streamed.compute(), expected)

    for order in (shards, reversed(shards)):
        merged = evalrs.RegressionEvaluator(METRICS)
        for shard in order:
            before = shard.compute()
            merged.merge(shard)
            assert shard.compute() == before
        assert_scores(merged.compute(), expected)

    while len(shards) > 1:
        combined = []
        for start in range(0, len(shards), 2):
            pair = evalrs.RegressionEvaluator(["mae"])
            for shard in shards[start:start + 2]:
                pair.merge(shard)
            combined.append(pair)
        shards = combined
    merged = evalrs.RegressionEvaluator(METRICS)
    merged.merge(shards[0])
    assert_scores(merged.compute(), expected)
    merged.merge(shards[0])
    merged.update(predictions, references)
    assert_scores(merged.compute(), expected)


@pytest.mark.parametrize("scale", [1.0, 2.0**-490, 2.0**490])
def test_represented_values_across_partitions(scale):
    rng = random.Random(37)
    references = [scale * rng.uniform(-0.25, 0.25) for _ in range(4099)]
    predictions = [y + scale * rng.uniform(-0.1, 0.15) for y in references]
    check_groupings(predictions, references, seed=19)


def test_offset_at_ulp_scale_across_partitions():
    rng = random.Random(23)
    offset = 2.0**500
    spacing = math.ulp(offset)
    references = [offset + spacing * rng.randrange(0, 12) for _ in range(514)]
    predictions = [y + spacing * rng.randrange(0, 4) for y in references]
    check_groupings(predictions, references, seed=67)


def test_signed_error_across_severe_cancellation():
    large = 2.0**500
    small = 2.0**-500
    predictions = ([large, small, -large, -small] * 1001) + [small]
    references = [0.0] * len(predictions)
    # The sum's condition number (sum of magnitudes divided by the absolute
    # signed sum) exceeds 2**1000. Require recovery of the tiny final term.
    assert exact_scores(predictions, references)["mean_error"] == Fraction(small) / len(predictions)
    check_groupings(predictions, references, seed=61)


def test_tiny_remainder_survives_sequential_cancellation():
    large, tiny = 2.0**300, 2.0**-80
    predictions = [large, 1.0] + [0.0] * 254 + [-1.0, -large, tiny] + [0.0] * 253
    references = [0.0] * len(predictions)
    expected = exact_scores(predictions, references)
    assert expected["mean_error"] == 2.0**-89
    assert_scores(evalrs.evaluate_regression(predictions, references, METRICS), expected)
    streamed = evalrs.RegressionEvaluator(METRICS)
    streamed.update(predictions, references)
    assert_scores(streamed.compute(), expected)


def test_off_center_variance_scores_near_zero():
    references = [-1.0, 1.0]
    predictions = [-math.ulp(1.0), math.ulp(1.0)]
    expected = exact_scores(predictions, references)
    assert 0 < expected["explained_variance"] < 1e-15
    check_groupings(predictions, references, seed=73)


def test_one_shot_range_and_streaming_atomicity():
    large = 1e200
    expected = exact_scores([large], [0.0])
    assert float(expected["mae"]) == float(expected["rmse"]) == large
    assert expected["mse"] > sys.float_info.max
    assert evalrs.evaluate_regression([large], [0.0], ["mae", "mean_error"]) == {
        "mae": large,
        "mean_error": large,
    }
    with pytest.raises(ValueError, match="squared error sum overflow"):
        evalrs.evaluate_regression([large], [0.0], ["rmse"])
    receiver = evalrs.RegressionEvaluator(["mae"])
    receiver.update([2.0], [1.0])
    with pytest.raises(ValueError, match="squared error sum overflow"):
        receiver.update([large], [0.0])
    assert receiver.compute() == {"mae": 1.0}


def test_subtraction_and_overflowing_sums_precede_finalization():
    largest = sys.float_info.max
    with pytest.raises(ValueError, match="residual overflow at index 0"):
        evalrs.evaluate_regression([largest, -largest], [-largest, largest], ["mean_error"])
    with pytest.raises(ValueError, match="absolute error sum overflow"):
        evalrs.evaluate_regression([largest, largest], [0.0, 0.0], ["mae"])

    predictions, references = [1e154, 1e154], [0.0, 0.0]
    expected = exact_scores(predictions, references)
    assert expected["mse"] < largest < 2 * expected["mse"]
    with pytest.raises(ValueError, match="squared error sum overflow"):
        evalrs.evaluate_regression(predictions, references, ["mse", "rmse"])

    parts = [evalrs.RegressionEvaluator(["mae"]) for _ in predictions]
    for part in parts:
        part.update([predictions[0]], [references[0]])
    with pytest.raises(ValueError, match="squared error sum overflow"):
        parts[0].merge(parts[1])
    assert [part.compute() for part in parts] == [{"mae": 1e154}] * 2


@pytest.mark.parametrize(
    ("predictions", "references", "message"),
    [
        ([0.0, math.nan], [0.0, math.inf], "predictions[1] must be finite"),
        ([0.0, 1.0], [0.0, math.inf], "references[1] must be finite"),
        ([0.0, 1.0, math.nan], [0.0, math.inf, 0.0], "references[1] must be finite"),
        (
            [0.0, sys.float_info.max, math.nan],
            [0.0, -sys.float_info.max, 0.0],
            "residual overflow at index 1",
        ),
        (
            [1e200] * 1031 + [math.nan],
            [0.0] * 1032,
            "predictions[1031] must be finite",
        ),
    ],
)
def test_validation_error_priority(predictions, references, message):
    with pytest.raises(ValueError) as direct:
        evalrs.evaluate_regression(predictions, references, METRICS)
    assert str(direct.value) == message
    state = evalrs.RegressionEvaluator(["mean_error"])
    state.update([2.0], [1.0])
    with pytest.raises(ValueError) as streamed:
        state.update(predictions, references)
    assert str(streamed.value) == message
    assert state.compute() == {"mean_error": 1.0}


def test_large_equal_variance_ratio_requires_representable_centered_sum():
    predictions, references = [0.0, 0.0], [1e200, -1e200]
    expected = exact_scores(predictions, references)
    assert expected["r2"] == expected["explained_variance"] == 0
    with pytest.raises(ValueError, match="squared error sum overflow"):
        evalrs.evaluate_regression(predictions, references, ["r2"])
    with pytest.raises(ValueError, match="reference central moment overflow"):
        evalrs.evaluate_regression(predictions, references, ["explained_variance"])
    with pytest.raises(ValueError, match="residual central moment overflow"):
        evalrs.evaluate_regression(references, predictions, ["explained_variance"])

    left = evalrs.RegressionEvaluator(["mae"])
    right = evalrs.RegressionEvaluator(["mean_error"])
    left.update([references[0]], [references[0]])
    right.update([references[1]], [references[1]])
    with pytest.raises(ValueError, match="reference central moment overflow"):
        left.merge(right)
    assert left.compute() == {"mae": 0.0}
    assert right.compute() == {"mean_error": 0.0}


def test_distinguishes_underflowed_reference_moment_from_constant_target():
    minimum = math.ulp(0.0)
    predictions, references = [0.0, 0.0], [0.0, 1e-200]
    expected = exact_scores(predictions, references)
    assert expected["r2"] == -1 and expected["explained_variance"] == 0
    actual = evalrs.evaluate_regression(predictions, references, METRICS)
    assert math.isnan(actual["r2"])
    assert math.isnan(actual["explained_variance"])
    assert actual["rmse"] == 0 < float(expected["rmse"])

    predictions, references = [minimum, minimum], [0.0, 0.0]
    expected = exact_scores(predictions, references)
    scores = evalrs.evaluate_regression(predictions, references, METRICS)
    assert scores["mae"] == scores["mean_error"] == float(expected["rmse"]) == minimum
    assert scores["mse"] == scores["rmse"] == 0
    assert scores["r2"] == expected["r2"] == 0
    assert scores["explained_variance"] == expected["explained_variance"] == 1


def test_squared_error_subnormal_boundary():
    for residual in [2.0**-538, 2.0**-537, 2.0**-536]:
        exact = exact_scores([residual], [0.0])
        scores = evalrs.evaluate_regression([residual], [0.0], METRICS)
        assert scores["mse"] == float(exact["mse"])
        assert scores["rmse"] == math.sqrt(float(exact["mse"]))
    residual = 2.0**-538
    assert evalrs.evaluate_regression([residual], [0.0], ["rmse"])["rmse"] == 0
