"""Batch comparators on prepared one-dimensional floating-point inputs.

The validated NumPy path checks operands and selected final statistics. It
does not match compensated prefix-overflow detection, stable weighted
products, or the native fixed-space moment and input handling.
"""

import math

import numpy as np


EPSILON = np.finfo(np.float64).eps


def _arrays(predictions, references, weights):
    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(references, dtype=np.float64)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    return p, y, w


def _finite(values):
    return np.isfinite(values).all()


def numpy_scores(predictions, references, metrics, weights=None, *, validate=False):
    p, y, w = _arrays(predictions, references, weights)
    if validate:
        if p.ndim != 1 or p.shape != y.shape or (w is not None and w.shape != p.shape):
            raise ValueError("expected equal-length vectors")
        if not (_finite(p) and _finite(y)):
            raise ValueError("nonfinite prediction or reference")
        if w is not None and (not _finite(w) or np.any(w < 0)):
            raise ValueError("invalid weight")
    residual = np.subtract(p, y)
    if validate and not _finite(residual):
        raise ValueError("nonfinite residual")
    if w is not None:
        positive = w > 0
        if not positive.all():
            p, y, w, residual = p[positive], y[positive], w[positive], residual[positive]
    if not residual.size:
        return dict.fromkeys(metrics, math.nan)

    weight_sum = float(residual.size) if w is None else float(w.sum())

    def checked(statistic):
        if validate and not math.isfinite(statistic):
            raise ValueError("nonfinite statistic")
        return float(statistic)

    def total(values):
        return checked(values.sum() if w is None else np.dot(values, w))

    def squares(values):
        if w is None:
            return checked(np.dot(values, values))
        return checked(np.dot(values * w, values))

    def center(values):
        shifted = np.subtract(values, values[0])
        shifted -= total(shifted) / weight_sum
        return shifted

    def variance_score(numerator, zero_numerator):
        if numerator == 0.0 and zero_numerator():
            return 1.0
        if target_m2 == 0.0:
            return 0.0 if np.all(y == y[0]) else math.nan
        return 1.0 - numerator / target_m2

    checked(weight_sum)
    requested = set(metrics)
    scores = {}
    if requested & {"mae", "max_error", "mape"}:
        absolute = np.abs(residual)
        if "mae" in requested:
            scores["mae"] = total(absolute) / weight_sum
        if "max_error" in requested:
            scores["max_error"] = float(absolute.max())
        if "mape" in requested:
            percentage = absolute / np.maximum(np.abs(y), EPSILON)
            scores["mape"] = total(percentage) / weight_sum
    if "mean_error" in requested:
        scores["mean_error"] = total(residual) / weight_sum
    if requested & {"mse", "rmse", "r2"}:
        sse = squares(residual)
        mse = sse / weight_sum
        if "mse" in requested:
            scores["mse"] = mse
        if "rmse" in requested:
            scores["rmse"] = math.sqrt(mse)
    if requested & {"r2", "explained_variance", "pearson"}:
        target_shifted = center(y)
        target_m2 = squares(target_shifted)
        if "r2" in requested:
            scores["r2"] = (
                variance_score(sse, lambda: not np.any(residual)) if y.size > 1 else math.nan
            )
        if "explained_variance" in requested:
            error_m2 = squares(center(residual))
            scores["explained_variance"] = variance_score(
                error_m2, lambda: np.all(residual == residual[0])
            )
        if "pearson" in requested:
            prediction_shifted = center(p)
            prediction_m2 = squares(prediction_shifted)
            if target_m2 == 0.0 or prediction_m2 == 0.0:
                scores["pearson"] = math.nan
            else:
                left = prediction_shifted if w is None else prediction_shifted * w
                covariance = checked(np.dot(left, target_shifted))
                coefficient = covariance / math.sqrt(target_m2) / math.sqrt(prediction_m2)
                scores["pearson"] = float(np.clip(coefficient, -1.0, 1.0))
    return {name: scores[name] for name in metrics}


def independent_scores(predictions, references, metrics, weights=None, *, offset=False):
    """Time individual library calls and independent formulas for missing metrics."""
    from scipy.stats import pearsonr
    from sklearn import metrics as sklearn

    p, y, w = _arrays(predictions, references, weights)
    if w is not None:
        positive = w > 0
        if not positive.all():
            p, y, w = p[positive], y[positive], w[positive]
    if not p.size:
        return dict.fromkeys(metrics, math.nan)

    if offset and {"r2", "explained_variance"}.intersection(metrics):
        # A common anchor keeps scikit-learn's centering accurate on the
        # offset workload. Share the transformed inputs across the two calls.
        center_y, center_p = y - y[0], p - y[0]
    else:
        center_y, center_p = y, p

    def coefficient():
        if p.size < 2:
            return math.nan
        if w is None:
            x, target = (p - p[0], y - y[0]) if offset else (p, y)
            return float(pearsonr(x, target).statistic)
        x, target = p - p[0], y - y[0]
        x -= np.average(x, weights=w)
        target -= np.average(target, weights=w)
        covariance = np.average(x * target, weights=w)
        prediction_variance = np.average(x * x, weights=w)
        target_variance = np.average(target * target, weights=w)
        if prediction_variance == 0 or target_variance == 0:
            return math.nan
        return float(covariance / math.sqrt(prediction_variance) / math.sqrt(target_variance))

    scores = {
        "mae": lambda: sklearn.mean_absolute_error(y, p, sample_weight=w),
        "mse": lambda: sklearn.mean_squared_error(y, p, sample_weight=w),
        "rmse": lambda: math.sqrt(sklearn.mean_squared_error(y, p, sample_weight=w)),
        "r2": lambda: (
            sklearn.r2_score(center_y, center_p, sample_weight=w) if y.size > 1 else math.nan
        ),
        "explained_variance": lambda: sklearn.explained_variance_score(
            center_y, center_p, sample_weight=w
        ),
        "mean_error": lambda: np.average(p - y, weights=w),
        "max_error": lambda: sklearn.max_error(y, p),
        "mape": lambda: sklearn.mean_absolute_percentage_error(y, p, sample_weight=w),
        "pearson": coefficient,
    }
    return {name: float(scores[name]()) for name in metrics}
