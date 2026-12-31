"""Verify MaxAE and MAPE through the public regression entry points."""

import math
import sys
import sysconfig
from fractions import Fraction

import numpy as np
import pytest

import evalrs

METRICS = ("mape", "max_error")
EPSILON = sys.float_info.epsilon
ARRAYS_SUPPORTED = (
    sys.implementation.name == "cpython" and not sysconfig.get_config_var("Py_GIL_DISABLED")
)


def oracle(predictions, references, weights=None):
    pairs = zip(predictions, references, strict=True)
    if weights is None:
        weights = [1] * len(predictions)
    values = [
        (Fraction(abs(p - y)), Fraction(max(abs(y), EPSILON)), Fraction(weight))
        for (p, y), weight in zip(pairs, weights, strict=True)
        if weight > 0
    ]
    return {
        "mape": float(sum(e * w / d for e, d, w in values) / sum(w for _, _, w in values)),
        "max_error": float(max(e for e, _, _ in values)),
    }


def workload(seed, weighted):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 3.0, size=513)
    y[::43] = 0.0
    y[2::41] = -EPSILON / 4
    p = y + rng.normal(0.0, 0.4, size=y.shape)
    p = p.astype(np.float32)
    w = rng.uniform(0.01, 4.0, size=y.shape) if weighted else None
    if weighted:
        w[1::7] = 0.0
    return p, y, w


@pytest.mark.parametrize("seed", [27, 38, 49])
@pytest.mark.parametrize("weighted", [False, True])
def test_randomized_matches_fraction(seed, weighted):
    p, y, w = workload(seed, weighted)
    kwargs = {"sample_weight": w.tolist()} if weighted else {}
    scores = evalrs.evaluate_regression(p.tolist(), y.tolist(), METRICS, **kwargs)
    assert tuple(scores) == METRICS
    exact = oracle(p.tolist(), y.tolist(), w.tolist() if weighted else None)
    assert scores == pytest.approx(exact, rel=3e-15, abs=0)


@pytest.mark.parametrize("weighted", [False, True])
def test_randomized_matches_sklearn(weighted):
    sklearn = pytest.importorskip("sklearn.metrics")
    p, y, w = workload(49, weighted)
    kwargs = {"sample_weight": w.tolist()} if weighted else {}
    scores = evalrs.evaluate_regression(p.tolist(), y.tolist(), METRICS, **kwargs)
    p64 = p.astype(np.float64)
    support = w > 0 if weighted else slice(None)
    assert scores["mape"] == pytest.approx(
        sklearn.mean_absolute_percentage_error(y, p64, sample_weight=w), rel=3e-15
    )
    assert scores["max_error"] == sklearn.max_error(y[support], p64[support])


@pytest.mark.skipif(not ARRAYS_SUPPORTED, reason="NumPy inputs require standard CPython")
def test_mixed_widths_and_strided_input():
    p = np.linspace(-5, 5, 514, dtype=np.float32)[1::2]
    y = np.linspace(-4, 4, 514, dtype=np.float64)[::2]
    w = np.linspace(0, 4, 514, dtype=np.float32)[::2]
    exact = oracle(p.tolist(), y.tolist(), w.tolist())
    actual = evalrs.evaluate_regression(p, y, METRICS, sample_weight=w)
    assert actual == pytest.approx(exact, rel=3e-15, abs=0)


def test_percentage_conventions():
    assert evalrs.evaluate_regression([-2.0], [-4.0], METRICS) == {
        "mape": 0.5,
        "max_error": 2.0,
    }
    for reference in (0.0, -0.0, EPSILON / 4, -EPSILON / 4):
        prediction = reference + EPSILON
        assert evalrs.evaluate_regression([prediction], [reference], METRICS) == {
            "mape": 1.0,
            "max_error": EPSILON,
        }
    assert evalrs.evaluate_regression([-5.0, 0.0], [-5.0, 0.0], METRICS) == {
        "mape": 0.0,
        "max_error": 0.0,
    }
    tiny = math.ulp(0.0)
    assert evalrs.evaluate_regression([tiny], [0.0], METRICS) == {
        "mape": sys.float_info.min,
        "max_error": tiny,
    }
    for output in (
        evalrs.evaluate_regression([], [], METRICS),
        evalrs.RegressionEvaluator(METRICS).compute(),
    ):
        assert all(map(math.isnan, output.values()))


def test_partial_plans_and_percentage_overflow():
    maximum = sys.float_info.max
    assert evalrs.evaluate_regression([maximum, maximum], [0, 0], ["max_error"]) == {
        "max_error": maximum,
    }
    assert evalrs.evaluate_regression([-1e200], [1e200], ["mape"]) == {"mape": 2.0}
    for predictions in ([maximum], [1e308 * EPSILON] * 2):
        with pytest.raises(ValueError, match=r"(?i)mape|percentage"):
            evalrs.evaluate_regression(predictions, [0.0] * len(predictions), ["mape"])
    with pytest.raises(ValueError, match=r"(?i)mape|percentage"):
        evalrs.evaluate_regression([1e300, 1.0], [0.0, 1.0], ["mape"], sample_weight=[1e-300, 1.0])


@pytest.mark.parametrize("metric", METRICS)
def test_duplicate_expansion_metric_rejected(metric):
    with pytest.raises(ValueError, match="duplicate regression metric"):
        evalrs.evaluate_regression([0.0], [0.0], [metric, "mae", metric])
    with pytest.raises(ValueError, match="duplicate regression metric"):
        evalrs.RegressionEvaluator([metric, "mae", metric])


def test_streaming_and_cross_plan_merges():
    rng = np.random.default_rng(42)
    y = rng.normal(0.0, 1.0, 257).tolist()
    p = (np.array(y) + rng.normal(0.0, 1.0, 257)).tolist()
    expected = oracle(p, y)
    receiver = evalrs.RegressionEvaluator(METRICS)
    receiver.update(p[:37], y[:37])
    shard = evalrs.RegressionEvaluator(["mae"], extended=True)
    for start in range(37, len(y), 17):
        shard.update(p[start : start + 17], y[start : start + 17])
    before = shard.compute()
    receiver.merge(shard)
    assert receiver.compute() == pytest.approx(expected, rel=3e-15)
    assert shard.compute() == before

    before = receiver.compute()
    with pytest.raises(ValueError, match=r"predictions\[1\]"):
        receiver.update([2.0, math.nan], [1.0, math.inf])
    assert receiver.compute() == before


def test_weighted_max_uses_positive_weight_support():
    p, y, w = [1000.0, 4.0, -3.0], [0.0, 2.0, -4.0], [0.0, 0.125, 10.0]
    expected = oracle(p, y, w)
    assert expected["max_error"] == 2.0
    assert evalrs.evaluate_regression(p, y, METRICS, sample_weight=w) == expected

    receiver = evalrs.RegressionEvaluator(METRICS)
    receiver.update(p[:2], y[:2], sample_weight=w[:2])
    receiver.update(p[2:], y[2:], sample_weight=w[2:])
    assert receiver.compute() == expected
    with pytest.raises(ValueError, match="predictions"):
        receiver.update([1.0, math.nan], [0.0, 0.0], sample_weight=[1.0, 0.0])
    assert receiver.compute() == expected


def test_weighted_percentage_overflow_is_atomic_on_merge():
    p = 4 * EPSILON
    receiver = evalrs.RegressionEvaluator(METRICS)
    source = evalrs.RegressionEvaluator(["mape"])
    receiver.update([p], [0.0], sample_weight=[3e307])
    source.update([p], [0.0], sample_weight=[3e307])
    with pytest.raises(ValueError, match=r"(?i)mape|percentage"):
        receiver.merge(source)
    assert receiver.compute() == {"mape": 4.0, "max_error": p}
    assert source.compute() == {"mape": 4.0}
