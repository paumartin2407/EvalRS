"""Benchmark the expanded regression APIs on prepared inputs and reference reductions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

import evalrs

from classification import memory_mib, version_info
from probability import layout, memory_live_mib
from regression_expansion_references import independent_scores, numpy_scores

LEGACY = ("mae", "mse", "rmse", "r2", "explained_variance", "mean_error")
ALL = LEGACY + ("max_error", "mape", "pearson")
PROFILES = {
    "legacy": LEGACY,
    "all": ALL,
    "variance": ("pearson", "r2", "explained_variance"),
    "absolute": ("mae", "max_error", "mape"),
    **{metric: (metric,) for metric in ALL[6:]},
}
CASES = (
    "ready", "streaming", "update", "compute", "merge", "pack", "packed",
    "numpy", "validated", "independent",
)


def inputs(args):
    rng = np.random.default_rng(args.seed)
    reference = rng.normal(3.0, 0.5, args.samples)
    error_scale = 0.03
    if args.distribution == "offset":
        reference += 2.0 ** (40 if args.dtype == args.reference_dtype == "float64" else 17)
    elif args.distribution == "near-zero":
        reference[::4] = 0
        reference[1::4] *= 2.0**-54
    elif args.distribution == "small-residual":
        error_scale = 1e-5
    elif args.distribution == "large-residual":
        error_scale = 4.0
    prediction = reference + rng.normal(0.0, error_scale, args.samples)
    values = [
        layout(prediction.astype(args.dtype), args.layout),
        layout(reference.astype(args.reference_dtype), args.layout),
    ]
    if args.weights != "none":
        weight = np.full(args.samples, 2.0)
        if args.weights in ("random", "sparse", "imbalanced"):
            weight = rng.uniform(0.1, 2.0, args.samples)
        if args.weights == "sparse":
            weight[1::2] = 0
            weight[2::4] = 0
        elif args.weights == "imbalanced":
            weight[1:] *= 2.0**-25
        values.append(layout(weight.astype(args.weight_dtype), args.layout))
    return tuple(values)


def timed(run, repeats, calls):
    for _ in range(3):
        for _ in range(calls):
            run()
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        for _ in range(calls):
            run()
        elapsed.append((time.perf_counter_ns() - start) / calls)
    return elapsed


def make_case(name, values, metrics, batch_size, *, offset=False):
    def ready(operands=values):
        if len(operands) == 2:
            return evalrs.evaluate_regression(*operands, metrics)
        return evalrs.evaluate_regression(*operands[:2], metrics, sample_weight=operands[2])

    def update(state, operands):
        if len(operands) == 2:
            state.update(*operands)
        else:
            state.update(*operands[:2], sample_weight=operands[2])

    def populated():
        state = evalrs.RegressionEvaluator(metrics)
        update(state, values)
        return state

    def pack():
        return tuple(np.ascontiguousarray(value) for value in values)

    if name == "ready":
        return ready
    if name == "pack":
        return pack
    if name == "packed":
        return lambda: ready(pack())
    if name == "update":
        return populated
    if name == "compute":
        return populated().compute
    if name == "merge":
        source, receiver = populated(), populated()
        return lambda: receiver.merge(source)
    if name == "streaming":
        batches = [
            tuple(value[start:start + batch_size] for value in values)
            for start in range(0, len(values[0]), batch_size)
        ]

        def stream():
            state = evalrs.RegressionEvaluator(metrics)
            for operands in batches:
                update(state, operands)
            return state.compute()

        return stream

    prediction, reference = values[:2]
    weight = values[2] if len(values) == 3 else None
    if name == "independent":
        return lambda: independent_scores(prediction, reference, metrics, weight, offset=offset)
    return lambda: numpy_scores(
        prediction, reference, metrics, weight, validate=name == "validated"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=250_000)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--reference-dtype", choices=("float32", "float64"))
    parser.add_argument("--weight-dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--layout", choices=("contiguous", "strided"), default="contiguous")
    parser.add_argument("--profile", choices=PROFILES, default="all")
    parser.add_argument("--weights", choices=("none", "uniform", "random", "sparse", "imbalanced"), default="none")
    parser.add_argument("--distribution", choices=(
        "normal", "offset", "near-zero", "small-residual", "large-residual",
    ), default="normal")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--memory-case", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.samples < 2 or args.batch_size < 1 or args.repeats < 1:
        parser.error("need at least two rows and positive batch size and repeats")
    args.reference_dtype = args.reference_dtype or args.dtype
    metrics = PROFILES[args.profile]
    values = inputs(args)
    offset = args.distribution == "offset"

    if args.memory_case:
        run = make_case(args.memory_case, values, metrics, args.batch_size, offset=offset)
        before = memory_live_mib()
        result = run()
        print(json.dumps({"pre_call_mib": before, "peak_mib": memory_mib(), "live_mib": memory_live_mib()}))
        del result
        return

    environment = version_info()
    environment["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    reference_source = Path(__file__).with_name("regression_expansion_references.py")
    environment["reference_sha256"] = hashlib.sha256(reference_source.read_bytes()).hexdigest()
    print(json.dumps({"environment": environment, "configuration": vars(args), "metrics": metrics}), flush=True)
    ref = make_case("numpy", values, metrics, args.batch_size)()
    for name in args.case or ("ready", "streaming", "numpy", "validated", "independent"):
        run = make_case(name, values, metrics, args.batch_size, offset=offset)
        delta = None
        if name not in ("pack", "merge", "update"):
            actual = run()
            expected = np.array([ref[metric] for metric in metrics])
            observed = np.array([actual[metric] for metric in metrics])
            np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)
            finite = np.isfinite(expected)
            delta = float(np.max(np.abs(expected[finite] - observed[finite]), initial=0))
        calls = 128 if args.samples < 1024 or name in ("compute", "merge") else 1
        if name == "independent":
            calls = 1
        samples = timed(run, args.repeats, calls)
        median = statistics.median(samples)
        memory = None
        if args.memory:
            command = [sys.executable, __file__, *sys.argv[1:], "--memory-case", name]
            memory = json.loads(subprocess.check_output(command, text=True))
        print(json.dumps({
            "case": name,
            "samples_ns": samples,
            "calls_per_sample": calls,
            "median_ns": median,
            "mad_ns": statistics.median(abs(sample - median) for sample in samples),
            "rows_per_second": None if name in ("merge", "compute") else args.samples * 1e9 / median,
            "max_abs_error": delta,
            "memory": memory,
        }), flush=True)


if __name__ == "__main__":
    main()
