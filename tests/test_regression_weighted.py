"""Independent checks for sample-weighted scalar regression."""

import math
import sys
import sysconfig
from fractions import Fraction

import numpy as np
import pytest

import evalrs


METRICS = (
    "mae", "mse", "rmse", "r2", "explained_variance", "mean_error",
    "max_error", "mape", "pearson",
)
RTOL = 1e-12
ATOL = 1e-13
NUMPY_INPUTS = sys.implementation.name == "cpython" and not sysconfig.get_config_var(
    "Py_GIL_DISABLED"
)


def fraction_oracle(predictions, references, weights):
    pairs = [
        tuple(Fraction(float(value)) for value in (p, r, w))
        for p, r, w in zip(predictions, references, weights)
        if w > 0
    ]
    if not pairs:
        return dict.fromkeys(METRICS, math.nan)

    p, y, weight = zip(*pairs)
    total = sum(weight)
    residual = [left - right for left, right in zip(p, y)]
    eps = Fraction(sys.float_info.epsilon)

    def reduce(values):
        return sum(w * value for w, value in zip(weight, values))

    def center(values):
        mean = reduce(values) / total
        return [v - mean for v in values]

    pc, yc, ec = map(center, (p, y, residual))
    p2 = reduce(v**2 for v in pc)
    y2 = reduce(v**2 for v in yc)
    e2 = reduce(v**2 for v in ec)
    sse = reduce(v**2 for v in residual)
    covariance = reduce(a * b for a, b in zip(pc, yc))
    mse = float(sse / total)

    def score(numerator):
        return float(1 - numerator / y2) if y2 else float(numerator == 0)

    # Compute the squared correlation exactly before converting to float.
    pearson = (
        (-1 if covariance < 0 else 1) * math.sqrt(float(covariance**2 / p2 / y2))
        if p2 and y2 else math.nan
    )
    return {
        "mae": float(reduce(map(abs, residual)) / total),
        "mse": mse,
        "rmse": math.sqrt(mse),
        "r2": score(sse) if len(pairs) > 1 else math.nan,
        "explained_variance": score(e2),
        "mean_error": float(reduce(residual) / total),
        "max_error": float(max(map(abs, residual))),
        "mape": float(reduce(abs(e) / max(abs(ref), eps) for e, ref in zip(residual, y)) / total),
        "pearson": pearson,
    }


def check(actual, expected):
    assert tuple(actual) == tuple(expected)
    assert actual == pytest.approx(expected, rel=RTOL, abs=ATOL, nan_ok=True)


@pytest.mark.parametrize("seed", [43, 79, 167])
def test_weighted_oracle_with_partitions_and_merge_orders(seed):
    rng = np.random.default_rng(seed)
    y = (rng.integers(-53, 54, 523) / 8).tolist()
    p = (np.array(y) + rng.integers(-13, 14, len(y)) / 32).tolist()
    w = (rng.integers(0, 29, len(y)) / 4).tolist()
    expected = fraction_oracle(p, y, w)
    check(evalrs.evaluate_regression(p, y, METRICS, sample_weight=w), expected)

    endpoints = [0, 1, 21, 33, 155, 181, 256, 257, 521, len(p)]
    streaming = evalrs.RegressionEvaluator(METRICS)
    shards = []
    for lo, hi in zip(endpoints, endpoints[1:]):
        shard = evalrs.RegressionEvaluator(["mean_error"])
        shard.update(p[lo:hi], y[lo:hi], sample_weight=w[lo:hi])
        shards.append(shard)
        streaming.update(p[lo:hi], y[lo:hi], sample_weight=w[lo:hi])
    check(streaming.compute(), expected)

    for order in (shards, reversed(shards)):
        merged = evalrs.RegressionEvaluator(METRICS)
        for shard in order:
            merged.merge(shard)
        check(merged.compute(), expected)
        check(merged.compute(), expected)

    def balanced(start, stop):
        if stop - start == 1:
            return shards[start]
        middle = (start + stop) // 2
        merged = evalrs.RegressionEvaluator(METRICS)
        merged.merge(balanced(start, middle))
        merged.merge(balanced(middle, stop))
        return merged

    check(balanced(0, len(shards)).compute(), expected)
    for lo, hi, shard in zip(endpoints, endpoints[1:], shards):
        expected_signed = fraction_oracle(p[lo:hi], y[lo:hi], w[lo:hi])["mean_error"]
        check(shard.compute(), {"mean_error": expected_signed})


def test_weighted_observation_replication_and_scaling():
    p, y = [2.0, -5.0, 1.0, 8.0, 3.0], [1.0, -3.0, 0.0, 11.0, 3.0]
    reference = evalrs.evaluate_regression(p, y, METRICS)
    for constant in (0.25, 1.0, 8.0):
        check(evalrs.evaluate_regression(p, y, METRICS, sample_weight=[constant] * len(p)), reference)

    weights = [3, 0, 2, 1, 5]
    repeated_p = [value for value, n in zip(p, weights) for _ in range(n)]
    repeated_y = [value for value, n in zip(y, weights) for _ in range(n)]
    expected = evalrs.evaluate_regression(repeated_p, repeated_y, METRICS)
    for scale in (2.0**-200, 1.0, 2.0**200):
        check(evalrs.evaluate_regression(p, y, METRICS, sample_weight=[n * scale for n in weights]), expected)


@pytest.mark.parametrize(
    "p,y,w",
    [
        ([], [], []),
        ([1e308, 4], [0, 1], [0, -0.0]),
        ([1e308, 4, -2], [0, 1, 1], [0, 4, 0]),
        ([4, 6, 1], [1, 1, 1], [1, 2, 3]),
        ([4, 4, 4], [1, 1, 1], [1, 20, 3]),
        ([1, 1, 1], [1, 1, 1], [1, 2, 3]),
        ([4, 4, 4], [1, 2, 3], [1, 20, 3]),
    ],
)
def test_weighted_support_and_degenerate_scores(p, y, w):
    expected = fraction_oracle(p, y, w)
    check(evalrs.evaluate_regression(p, y, METRICS, sample_weight=w), expected)
    state = evalrs.RegressionEvaluator(METRICS)
    state.update(p, y, sample_weight=w)
    check(state.compute(), expected)


@pytest.mark.parametrize(
    "p,y,w",
    [
        ([1e100, 1.125, 2.25, 2.75], [1e100, 1.0, 2.0, 3.0], [1e-210, 1.0, 2.0, 3.0]),
        ([0.0, 2e160], [0.0, 1e160], [1e100, 1e-230]),
        ([2e160, 0.0], [1e160, 0.0], [1e-230, 1e100]),
        ([2.0**48 + v for v in (0.125, 1, 1.875, 3.25)],
         [2.0**48 + v for v in (0, 1, 2, 3)], [1e-8, 1e3, 2, 3]),
    ],
)
def test_weighted_large_offsets_and_imbalanced_weights(p, y, w):
    expected = fraction_oracle(p, y, w)
    check(evalrs.evaluate_regression(p, y, METRICS, sample_weight=w), expected)
    shards = []
    for prediction, reference, weight in zip(p, y, w):
        shard = evalrs.RegressionEvaluator(["max_error"])
        shard.update([prediction], [reference], sample_weight=[weight])
        shards.append(shard)
    for order in (shards, reversed(shards)):
        actual = evalrs.RegressionEvaluator(METRICS)
        for shard in order:
            actual.merge(shard)
        check(actual.compute(), expected)
    if expected["mae"] != 0:
        actual = evalrs.evaluate_regression(p, y, METRICS, sample_weight=w)
        assert actual["mae"] == pytest.approx(expected["mae"], rel=RTOL, abs=0)


@pytest.mark.parametrize(
    "p,y,w,error",
    [
        ([1], [0], [], "sample_weight must have the same length"),
        ([1, 2], [0], [1], "predictions and references must have the same length"),
        ([1, 2], [0, 0], [1, -0.01], r"sample_weight\[1\].*finite and nonnegative"),
        ([1, 2], [0, 0], [1, math.inf], r"sample_weight\[1\].*finite and nonnegative"),
        ([1, 2], [0, 0], [1, math.nan], r"sample_weight\[1\].*finite and nonnegative"),
        ([1, math.nan], [0, 0], [1, 0], r"predictions\[1\].*finite"),
        ([1, 2], [0, math.inf], [1, 0], r"references\[1\].*finite"),
        ([1, 1e308], [0, -1e308], [1, 0], "residual overflow at index 1"),
        ([0, 0], [0, 0], [1e308, 1e308], "total weight overflow"),
        ([1e150, 1e150], [1, 1], [1e8, 1e8], "squared error sum overflow"),
    ],
)
def test_weighted_validation_and_failed_update_atomicity(p, y, w, error):
    state = evalrs.RegressionEvaluator(METRICS)
    state.update([3, 5], [1, 4], sample_weight=[1, 2])
    expected = state.compute()
    for call in (
        lambda: evalrs.evaluate_regression(p, y, METRICS, sample_weight=w),
        lambda: state.update(p, y, sample_weight=w),
    ):
        with pytest.raises(ValueError, match=error):
            call()
    check(state.compute(), expected)


@pytest.mark.parametrize("p,y,w,label", [(0, 0, 1e308, "total weight"), (1e150, 1, 1e8, "squared error sum")])
def test_weighted_failed_merge_atomicity(p, y, w, label):
    target = evalrs.RegressionEvaluator(METRICS)
    shard = evalrs.RegressionEvaluator(["mae"])
    for state in (target, shard):
        state.update([p], [y], sample_weight=[w])
    before_target = target.compute()
    before_shard = shard.compute()
    with pytest.raises(ValueError, match=f"{label} overflow"):
        target.merge(shard)
    check(target.compute(), before_target)
    check(shard.compute(), before_shard)


def test_zero_weight_does_not_establish_mode_and_cannot_hide_invalid_values():
    clean = evalrs.RegressionEvaluator(METRICS)
    clean.update([1e308], [0], sample_weight=[0])
    assert all(map(math.isnan, clean.compute().values()))
    clean.update([2, 5], [1, 2])
    expected = clean.compute()
    clean.update([1e308], [0], sample_weight=[0])
    check(clean.compute(), expected)

    weighted = evalrs.RegressionEvaluator(METRICS)
    weighted.update([2, 5], [1, 2], sample_weight=[1, 2])
    before = weighted.compute()
    for target, source in ((clean, weighted), (weighted, clean)):
        initial = target.compute()
        with pytest.raises(ValueError, match="incompatible regression states"):
            target.merge(source)
        check(target.compute(), initial)
    with pytest.raises(ValueError, match="incompatible regression states"):
        weighted.update([7, 9], [4, 5])
    with pytest.raises(ValueError, match="incompatible regression states"):
        clean.update([7, 9], [4, 5], sample_weight=[1, 1])
    weighted.update([], [])
    empty = evalrs.RegressionEvaluator(METRICS)
    empty.update([1], [1], sample_weight=[0])
    weighted.merge(empty)
    empty.merge(weighted)
    check(empty.compute(), before)
    check(weighted.compute(), before)
    check(clean.compute(), expected)


def test_unweighted_extended_state_compatibility():
    legacy = evalrs.RegressionEvaluator(["mse"])
    legacy.update([2, 4], [1, 3])
    incomplete = legacy.compute()
    full = evalrs.RegressionEvaluator(METRICS)
    with pytest.raises(ValueError, match="incompatible regression states"):
        full.merge(legacy)
    assert all(map(math.isnan, full.compute().values()))
    assert legacy.compute() == incomplete

    p, y = [2, 4, 1, 3], [1, 3, 0, 5]
    extension = evalrs.RegressionEvaluator(["mse"], extended=True)
    extension.update(p[:2], y[:2])
    full.merge(extension)
    full.update(p[2:], y[2:])
    check(full.compute(), evalrs.evaluate_regression(p, y, METRICS))
    legacy.merge(full)
    combined_p, combined_y = p[:2] + p, y[:2] + y
    check(legacy.compute(), evalrs.evaluate_regression(combined_p, combined_y, ["mse"]))


def test_weighted_partial_profiles_do_not_collect_unrequested_statistics():
    expected = {"max_error": 1e200, "mae": 1e200}
    check(
        evalrs.evaluate_regression([1e200], [0], tuple(expected), sample_weight=[1]),
        expected,
    )
    state = evalrs.RegressionEvaluator(["mae"])
    with pytest.raises(ValueError, match="squared error sum overflow"):
        state.update([1e200], [0], sample_weight=[1])
    assert math.isnan(state.compute()["mae"])
    # The unweighted squares would overflow or round to zero. Weighting
    # one factor before squaring preserves finite intermediate aggregates.
    check(
        evalrs.evaluate_regression([0.0, 1e160], [0.0, 0.0], ["mse"], sample_weight=[1.0, 1e-100]),
        {"mse": 1e220},
    )
    check(
        evalrs.evaluate_regression([0.0, 0.0], [0.0, 1e-200], ["r2", "explained_variance"], sample_weight=[1e200, 1e200]),
        {"r2": -1.0, "explained_variance": 0.0},
    )


@pytest.mark.skipif(not NUMPY_INPUTS, reason="requires supported NumPy input")
def test_weighted_mixed_widths_and_misaligned_strided_input():
    prediction = np.array([3, -2, 6, 9], dtype=np.float32)[::-1]
    references = np.array([1, 2, 4, 8], dtype=np.float64)
    weight = np.ndarray(shape=(8,), dtype=np.float32, buffer=bytearray(33), offset=1)[::2]
    weight[:] = [2.0, 0.0, 1.25, 5.0]
    expected = fraction_oracle(prediction, references, weight)
    check(evalrs.evaluate_regression(prediction, references, METRICS, sample_weight=weight), expected)
    state = evalrs.RegressionEvaluator(METRICS)
    state.update(prediction, references, sample_weight=weight)
    check(state.compute(), expected)


def test_weighted_matches_independent_sklearn_metrics():
    sklearn = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(20261230)
    y = rng.normal(3.0, 2.0, 1_003)
    p = y + rng.normal(0.7, 0.4, len(y))
    w = rng.lognormal(size=len(y))
    w[::3] = 0.0
    args = {"sample_weight": w}
    expected = {
        "mae": sklearn.mean_absolute_error(y, p, **args),
        "mse": sklearn.mean_squared_error(y, p, **args),
        "rmse": math.sqrt(sklearn.mean_squared_error(y, p, **args)),
        "r2": sklearn.r2_score(y, p, **args),
        "explained_variance": sklearn.explained_variance_score(y, p, **args),
        "mean_error": np.average(p - y, weights=w),
        "max_error": sklearn.max_error(y[w > 0], p[w > 0]),
        "mape": sklearn.mean_absolute_percentage_error(y, p, **args),
        "pearson": fraction_oracle(p, y, w)["pearson"],
    }
    check(evalrs.evaluate_regression(p.tolist(), y.tolist(), METRICS, sample_weight=w.tolist()), expected)


@pytest.mark.parametrize("size", [255, 256, 257, 513])
def test_weighted_block_boundary_with_opposite_offsets_and_unequal_weights(size):
    y = [(-1.0 if i < 256 else 1.0) * 2.0**48 + (i % 5) / 8 for i in range(size)]
    p = [value + (i % 3 - 1) / 8 for i, value in enumerate(y)]
    w = [0.0 if i % 11 == 0 else (i % 3 + 1) * (2.0**-24 if i < 256 else 2.0**24)
         for i in range(size)]
    expected = fraction_oracle(p, y, w)
    check(evalrs.evaluate_regression(p, y, METRICS, sample_weight=w), expected)

    state = evalrs.RegressionEvaluator(METRICS)
    for start in range(0, size, 256):
        shard = evalrs.RegressionEvaluator(METRICS)
        stop = start + 256
        shard.update(p[start:stop], y[start:stop], sample_weight=w[start:stop])
        state.merge(shard)
    check(state.compute(), expected)


@pytest.mark.parametrize("support", [0, 1, 2])
def test_weighted_block_sparse_support_and_late_errors(support):
    p = [3.0, 5.0] * 130
    y = [2.0, 4.5] * 130
    w = [0.0] * len(p)
    for index in (254, 259)[:support]:
        w[index] = 2.0
    expected = fraction_oracle(p, y, w)
    check(evalrs.evaluate_regression(p, y, METRICS, sample_weight=w), expected)
    state = evalrs.RegressionEvaluator(METRICS)
    state.update(p, y, sample_weight=w)
    p[258] = math.nan
    w[259] = -1.0
    with pytest.raises(ValueError, match=r"predictions\[258\].*finite"):
        state.update(p, y, sample_weight=w)
    p[258] = 3.0
    with pytest.raises(ValueError, match=r"sample_weight\[259\].*finite and nonnegative"):
        state.update(p, y, sample_weight=w)
    check(state.compute(), expected)


def test_weighted_blocks_keep_ordered_signed_sum_and_replay_extreme_tail():
    p = [float(2**53), 1.0, -float(2**53), 1.0] * 150
    y = [0.0] * len(p)
    w = [1.0] * len(p)
    expected = fraction_oracle(p, y, w)
    assert expected["mean_error"] == 0.5
    check(evalrs.evaluate_regression(p, y, METRICS, sample_weight=w), expected)

    p.extend([2.0**512, -2.0**512])
    y.extend([2.0**512, -2.0**512])
    w.extend([2.0**-400, 2.0**-400])
    check(evalrs.evaluate_regression(p, y, METRICS, sample_weight=w), fraction_oracle(p, y, w))
