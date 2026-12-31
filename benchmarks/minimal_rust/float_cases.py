"""Existing floating-point workloads and references for the Minimal Rust matrix."""

from __future__ import annotations

import math
from types import SimpleNamespace
import warnings

import numpy as np
from scipy.stats import ConstantInputWarning

import probability as probability_reference
import regression_expansion as expanded
from regression_expansion_references import independent_scores, numpy_scores
from runner import Workload


# The original float suite and the regression optimization matrix used the
# zero-centered generator. The expansion matrix used a different seeded
# center and prediction scale. Keep their generators separate.
LEGACY_REGRESSION = (
    ("legacy-small", dict(samples=1_000, batch_size=128, lists=True)),
    ("legacy-f64", dict(samples=250_000, batch_size=8_192)),
    ("legacy-f32-large", dict(samples=2_000_000, dtype="float32", batch_size=32_768)),
    ("legacy-offset", dict(samples=250_000, distribution="offset", batch_size=997)),
    ("legacy-strided", dict(samples=250_000, distribution="small-residual", layout="strided")),
    ("legacy-seven", dict(samples=7, batch_size=2, lists=True)),
    ("legacy-small-batch", dict(samples=1_000, batch_size=64, lists=True)),
    ("legacy-low-variance", dict(samples=10_000, distribution="low-variance", batch_size=64)),
    ("legacy-constant-f32", dict(samples=100_000, dtype="float32", distribution="constant")),
    ("legacy-mixed-width", dict(samples=1_000_000, dtype="float32", reference_dtype="float64", batch_size=8_192)),
    ("legacy-cancellation", dict(samples=250_000, distribution="cancellation")),
    ("legacy-mixed-magnitude", dict(samples=250_000, distribution="mixed-magnitude")),
    ("legacy-native-size", dict(samples=1_000_000, batch_size=8_192)),
    ("legacy-native-offset-size", dict(samples=1_000_000, distribution="offset", batch_size=997)),
    *(
        (f"legacy-batch-{batch}", dict(samples=10_000, batch_size=batch))
        for batch in (32, 65, 256)
    ),
)

EXPANDED_REGRESSION = (
    ("expanded-f64", {}),
    *(
        (f"expanded-size-{size}", dict(samples=size, batch_size=257))
        for size in (7, 255, 256, 257, 1_000, 10_000)
    ),
    ("expanded-offset-mixed-width", dict(
        samples=1_000_000, dtype="float32", reference_dtype="float64",
        distribution="offset", batch_size=8_192,
    )),
    ("expanded-f32-large", dict(samples=2_000_000, dtype="float32")),
    *(
        (f"weighted-{weight}", dict(weights=weight, weight_dtype="float32"))
        for weight in ("uniform", "random", "sparse", "imbalanced")
    ),
    ("weighted-f32-large", dict(
        samples=2_000_000, dtype="float32", weights="random", weight_dtype="float32",
    )),
    ("weighted-near-zero-strided", dict(
        weights="sparse", distribution="near-zero", layout="strided", batch_size=256,
    )),
    ("weighted-imbalanced-large-residual", dict(
        samples=10_000, weights="imbalanced", distribution="large-residual", batch_size=47,
    )),
)

PROBABILITIES = (
    ("binary-small", dict(samples=1_000, classes=2, batch_size=128, lists=True)),
    ("binary-f32", dict(samples=100_000, classes=2, dtype="float32", calibration_bins=10)),
    ("multiclass-reversed-sharp", dict(
        samples=100_000, classes=10, layout="reversed", distribution="sharp", top_k=(1, 3, 5),
    )),
    ("wide-f32", dict(samples=8_192, classes=512, dtype="float32", batch_size=512,
                      calibration_bins=32, top_k=(1, 5, 20))),
    ("wide-f32-default-bins", dict(samples=8_192, classes=512, dtype="float32", batch_size=512)),
    ("fortran", dict(samples=25_000, classes=32, layout="fortran", batch_size=512,
                     calibration_bins=128, top_k=(1, 3, 10))),
    ("wide-f64", dict(samples=8_192, classes=512, batch_size=512, top_k=(1, 5, 20))),
    ("wide-boundary", dict(samples=8_192, classes=512, batch_size=512, distribution="boundary")),
    ("wide-softmax-f32", dict(samples=8_192, classes=512, dtype="float32",
                             batch_size=512, distribution="softmax", top_k=(1, 5, 20))),
    ("sharp-strided", dict(samples=18_000, classes=32, batch_size=512, layout="strided",
                          distribution="sharp", top_k=(1, 5, 20))),
    ("uniform-wide", dict(samples=4_096, classes=1_024, batch_size=256, distribution="uniform")),
    ("endpoints-f32", dict(samples=1_000, classes=8, batch_size=128, dtype="float32",
                           distribution="endpoints", lists=True)),
    ("multiclass-contiguous", dict(samples=100_000, classes=10)),
)


def legacy_regression_inputs(args):
    rng = np.random.default_rng(args.seed)
    n = args.samples
    y = rng.normal(0.0, 0.25, size=n)
    scale = 0.03
    if args.distribution == "offset":
        y += 2.0**(40 if args.dtype == "float64" else 17)
    if args.distribution == "small-residual":
        scale = 1e-5
    if args.distribution == "low-variance":
        y *= 2.0**-30
        scale = 2.0**-35
    if args.distribution == "constant":
        y.fill(0.25)
    p = y + rng.normal(0.0, scale, size=n)
    if args.distribution == "cancellation":
        y.fill(0.0)
        p = np.resize([2.0**48, 1.0, -2.0**48, 1.0], n)
    if args.distribution == "mixed-magnitude":
        y *= np.resize([2.0**-80, 1.0, 2.0**80], n)
        p *= np.resize([2.0**-80, 1.0, 2.0**80], n)
    return (
        probability_reference.layout(p.astype(args.dtype), args.layout),
        probability_reference.layout(y.astype(args.reference_dtype), args.layout),
    )


def regression_workload(name, overrides, *, legacy_generator=False):
    settings = dict(
        samples=250_000, batch_size=4_096, seed=42, dtype="float64", reference_dtype=None,
        weight_dtype="float64", weights="none", distribution="normal", layout="contiguous",
        lists=False,
    )
    settings.update(overrides)
    settings["reference_dtype"] = settings["reference_dtype"] or settings["dtype"]
    return regression_case(
        name, settings,
        (legacy_regression_inputs if legacy_generator else expanded.inputs)(SimpleNamespace(**settings)),
    )


def regression_case(name, settings, values, *, exact_signed=False):
    prediction, reference = values[:2]
    weight = values[2] if len(values) == 3 else None
    distribution = settings["distribution"]
    stress = distribution in {
        "offset", "low-variance", "cancellation", "mixed-magnitude", "near-zero", "large-residual",
    }
    weighted = weight is not None

    def trusted(metrics):
        return numpy_scores(prediction, reference, metrics, weight)

    def expected(metrics):
        result = trusted(metrics)
        if exact_signed and "mean_error" in metrics:
            result["mean_error"] = math.fsum(prediction - reference) / len(reference)
        return result

    def library(metrics):
        # SciPy's constant-input Pearson warning accompanies the expected NaN.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConstantInputWarning)
            return independent_scores(prediction, reference, metrics, weight, offset=distribution == "offset")

    def comparators(metrics, profile):
        if profile == "streaming":
            return {"evalrs_streaming": expanded.make_case("streaming", values, metrics, settings["batch_size"])}
        result = {
            "numpy_trusted": lambda: trusted(metrics),
            "numpy_validated": lambda: numpy_scores(prediction, reference, metrics, weight, validate=True),
        }
        if profile in ("A", "B"):
            result["sklearn_independent"] = lambda: library(metrics)
        return result

    combinations = {
        "mse-rmse": ("mse", "rmse"),
        "r2-explained-variance": ("r2", "explained_variance"),
        "variance": expanded.PROFILES["variance"],
        "absolute": expanded.PROFILES["absolute"],
    }
    if weighted:
        combinations["weighted-errors"] = ("mae", "mse", "rmse", "mean_error", "max_error", "mape")
    else:
        combinations["legacy-six"] = expanded.LEGACY

    return Workload(
        domain="weighted_regression" if weighted else "regression",
        name=name,
        arrays=values,
        metrics=expanded.ALL,
        combinations=combinations,
        reference=expected,
        comparators=comparators,
        config={**settings, "numerical_stress": stress},
    )


def probability_workload(name, overrides):
    settings = dict(
        samples=10_000, classes=5, batch_size=4_096, seed=42, dtype="float64",
        layout="contiguous", top_k=None, calibration_bins=15, lists=False,
        distribution="broad", normalization_atol=probability_reference.DEFAULT_NORMALIZATION_ATOL,
    )
    settings.update(overrides)
    settings["top_k"] = settings["top_k"] or (1, min(5, settings["classes"]))
    args = SimpleNamespace(**settings)
    p, y = probability_reference.make_workload(args)
    all_k = f"top_k_accuracy_{args.classes}"
    # The validation-only path at k=K uses no rank computation. Retain the
    # original fused metric set in D on workloads where k=K was absent.
    top_k = tuple(f"top_k_accuracy_{k}" for k in args.top_k)
    original = ("log_loss", "brier_score", "ece", *top_k)
    metrics = tuple(dict.fromkeys((*original, all_k)))
    combinations = {
        "loss-and-brier": ("log_loss", "brier_score"),
        "top-k-thresholds": top_k,
    }
    if original != metrics:
        combinations["original-fused"] = original

    def expected(metrics):
        return probability_reference.numpy_probability(p, y, metrics, args.calibration_bins)

    def validated(metrics):
        probability_reference.validate_numpy_probability(p, y, args.classes, args.normalization_atol)
        return probability_reference.numpy_probability(p, y, metrics, args.calibration_bins, direct=True)

    def library(metrics):
        # The reference API may warn about allowed float32 quantization or
        # deliberately near-boundary float64 probabilities after widening.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"The y_prob values do not sum to one\.")
            return probability_reference.sklearn_probability(p, y, metrics, args.calibration_bins)

    def comparators(metrics, profile):
        if profile == "streaming":
            stream = probability_reference.cases_for(args, p, y, metrics, ("streaming",))["streaming"]
            return {"evalrs_streaming": lambda: stream.run()[0]}
        result = {
            "numpy_trusted": lambda: probability_reference.numpy_probability(
                p, y, metrics, args.calibration_bins, direct=True,
            ),
            "numpy_sorting": lambda: expected(metrics),
            "numpy_validated": lambda: validated(metrics),
        }
        if profile in ("A", "B"):
            result["sklearn_independent"] = lambda: library(metrics)
        return result

    return Workload(
        domain="probability", name=name, arrays=(p, y), metrics=metrics, combinations=combinations,
        reference=expected, comparators=comparators,
        config={**settings, "bins": args.calibration_bins},
    )


def cases():
    for name, overrides in LEGACY_REGRESSION:
        yield regression_workload(name, overrides, legacy_generator=True)
    for name, overrides in EXPANDED_REGRESSION:
        yield regression_workload(name, overrides)
    # This companion to the historical cancellation shape deliberately loses
    # the low-order terms in a plain binary64 sum. The exact signed-error
    # reference makes the expected limitation visible in the raw results.
    prediction = np.tile([2.0**53, 1.0, -(2.0**53), 1.0], 16_384)
    reference = np.zeros_like(prediction)
    yield regression_case(
        "signed-cancellation-limit",
        dict(samples=len(prediction), batch_size=4_096, seed=None, dtype="float64",
             reference_dtype="float64", distribution="cancellation", layout="contiguous"),
        (prediction, reference),
        exact_signed=True,
    )
    for name, overrides in PROBABILITIES:
        yield probability_workload(name, overrides)
