"""Pearson checks against exact centered products and an optional SciPy reference."""

from decimal import Decimal, localcontext
from fractions import Fraction
import math
import random

import pytest

import evalrs


def pearson(predictions, references):
    return evalrs.evaluate_regression(predictions, references, ["pearson"])["pearson"]


def exact_pearson(predictions, references):
    count = len(predictions)
    if count < 2:
        return math.nan
    predictions = list(map(Fraction, predictions))
    references = list(map(Fraction, references))
    prediction_mean = sum(predictions) / count
    reference_mean = sum(references) / count
    x = [prediction - prediction_mean for prediction in predictions]
    y = [reference - reference_mean for reference in references]
    prediction_m2 = sum(delta**2 for delta in x)
    reference_m2 = sum(delta**2 for delta in y)
    if not prediction_m2 or not reference_m2:
        return math.nan
    cross = sum(a * b for a, b in zip(x, y, strict=True))
    with localcontext() as context:
        context.prec = 100

        def decimal(value):
            return Decimal(value.numerator) / Decimal(value.denominator)

        return float(decimal(cross) / decimal(prediction_m2 * reference_m2).sqrt())


def assert_coefficient(actual, expected):
    if math.isnan(expected):
        assert math.isnan(actual)
    else:
        assert -1.0 <= actual <= 1.0
        # The absolute tolerance covers near-zero covariance.
        assert abs(actual - expected) <= 64 * math.ulp(1.0)


@pytest.mark.parametrize(
    ("predictions", "references"),
    [([], []), ([2.0], [1.0]), ([4.0, 4.0], [1.0, 2.0]), ([1.0, 2.0], [4.0, 4.0])],
)
def test_undefined_pearson(predictions, references):
    assert math.isnan(pearson(predictions, references))


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("exponents", [(0, 0), (400, 400), (-400, -400), (450, -450)])
def test_pearson_normalizes_without_a_variance_product(sign, exponents):
    p_exp, r_exp = exponents
    values = [-4, -2, 1, 7, 12]
    predictions = [math.ldexp(i, p_exp) for i in values]
    references = [math.ldexp(sign * i, r_exp) for i in values]
    assert_coefficient(pearson(predictions, references), sign)


@pytest.mark.parametrize("length", [255, 256, 257, 1025])
def test_pearson_at_large_offsets_across_partitions(length):
    rng = random.Random(165)
    step = math.ulp(2.0**100)
    predictions = []
    references = []
    for _ in range(length):
        y = rng.randrange(0, 8)
        references.append(2.0**100 + y * step)
        predictions.append(2.0**100 + (y + rng.randrange(-2, 3)) * step)
    expected = exact_pearson(predictions, references)
    assert_coefficient(pearson(predictions, references), expected)

    shards = []
    streaming = evalrs.RegressionEvaluator(["pearson"])
    start = 0
    while start < length:
        stop = start + rng.randrange(1, 25)
        shard = evalrs.RegressionEvaluator(["mae"], extended=True)
        args = predictions[start:stop], references[start:stop]
        shard.update(*args)
        streaming.update(*args)
        shards.append(shard)
        start = stop
    assert_coefficient(streaming.compute()["pearson"], expected)

    for order in (shards, reversed(shards)):
        merged = evalrs.RegressionEvaluator(["pearson"])
        for shard in order:
            merged.merge(shard)
        assert_coefficient(merged.compute()["pearson"], expected)

    while len(shards) > 1:
        parents = []
        for start in range(0, len(shards), 2):
            parent = evalrs.RegressionEvaluator(["mae"], extended=True)
            for shard in shards[start : start + 2]:
                parent.merge(shard)
            parents.append(parent)
        shards = parents
    balanced = evalrs.RegressionEvaluator(["pearson"])
    balanced.merge(shards[0])
    assert_coefficient(balanced.compute()["pearson"], expected)


def test_pearson_uses_prediction_moments_when_reference_and_residual_dominate():
    predictions = [1.0, 4.0, 2.0, -3.0]
    references = [2.0**120, -(2.0**120), 2.0**119, 0.0]
    # The first three rounded residuals erase the prediction entirely.
    assert_coefficient(pearson(predictions, references), exact_pearson(predictions, references))


def test_pearson_with_near_zero_covariance():
    predictions = [1.0, -1.0, -1.0, math.nextafter(1.0, 2.0)]
    references = [-1.0, -1.0, 1.0, 1.0]
    assert_coefficient(pearson(predictions, references), exact_pearson(predictions, references))


def test_pearson_underflow_and_overflow():
    assert math.isnan(pearson([-1e-200, 1e-200], [-1.0, 1.0]))
    with pytest.raises(ValueError, match="overflow"):
        pearson([-1e200, 1e200], [-1.0, 1.0])


def test_pearson_matches_scipy_for_represented_values():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = random.Random(1943)
    references = [rng.gauss(0.0, 1.0) for _ in range(1001)]
    predictions = [0.2 * y + rng.gauss(0.0, 1.0) for y in references]
    expected = scipy_stats.pearsonr(predictions, references).statistic
    assert_coefficient(pearson(predictions, references), expected)
    assert_coefficient(pearson(predictions, references), exact_pearson(predictions, references))


def test_pearson_block_boundary_preserves_moment_range_and_validation():
    n = 257
    constant = [1.0] * n
    tiny = [math.ldexp((-1.0) ** i, -535) for i in range(n)]
    assert_coefficient(pearson(tiny, tiny), 1.0)

    overflowing = constant.copy()
    overflowing[10] = 1e200
    invalid = constant.copy()
    invalid[256] = math.nan
    with pytest.raises(ValueError, match=r"references\[256\] must be finite"):
        pearson(overflowing, invalid)
    with pytest.raises(ValueError, match="prediction central moment"):
        pearson(overflowing, constant)


def test_pearson_joint_block_scores_match_split_metric_plans():
    rng = random.Random(548)
    references = [2.0**40 + rng.uniform(-0.25, 0.25) for _ in range(1537)]
    predictions = [y + rng.uniform(-0.02, 0.02) for y in references]
    metrics = ["pearson", "r2", "explained_variance", "mean_error", "mse"]
    joint = evalrs.evaluate_regression(predictions, references, metrics)
    split = {
        metric: evalrs.evaluate_regression(predictions, references, [metric])[metric]
        for metric in metrics
    }
    assert tuple(joint) == tuple(metrics)
    assert joint == pytest.approx(split, rel=1e-12, abs=1e-14)
