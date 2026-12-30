"""Categorical probability benchmarks on prepared inputs and release wheels."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np
from sklearn import metrics as sklearn

import evalrs

from classification import memory_mib, version_info


EPSILON = np.finfo(np.float64).eps
DEFAULT_NORMALIZATION_ATOL = 2.0**-20
RTOL, ATOL = 1e-10, 1e-12
BATCH_ELEMENTS = 1 << 20


@dataclass(frozen=True)
class Case:
    run: Callable[[], object]
    boundary: str
    checks_scores: bool = True
    calls: int = 1


def layout(array, style):
    if style == "contiguous":
        return array
    if style == "fortran":
        return np.asfortranarray(array)
    if style == "reversed":
        backing = np.empty_like(array)
        result = backing[::-1]
    else:
        backing = np.empty((*array.shape[:-1], 2 * array.shape[-1]), dtype=array.dtype)
        result = backing[..., ::2]
    result[...] = array
    return result


def make_workload(args):
    rng = np.random.default_rng(args.seed)
    n = args.samples
    if args.distribution == "softmax":
        p = rng.normal(size=(n, args.classes))
        p -= p.max(axis=1, keepdims=True)
        np.exp(p, out=p)
    elif args.distribution == "uniform":
        p = np.ones((n, args.classes))
    else:
        p = rng.random((n, args.classes))
    if args.distribution == "sharp":
        np.power(p, 40, out=p)
    p /= p.sum(axis=1, keepdims=True)
    y = rng.integers(args.classes, size=n, dtype=np.int32)
    if args.distribution == "boundary":
        half_mass = np.dtype(args.dtype).type((1.0 + 0.75 * args.normalization_atol) / 2.0)
        if 2.0 * float(half_mass) - 1.0 > args.normalization_atol:
            half_mass = np.nextafter(half_mass, type(half_mass)(0.5))
        p.fill(0.0)
        p[:, :2] = half_mass
    elif args.distribution == "endpoints":
        p[::2] = 0.0
        p[::2, 0] = 1.0
        p[1::4] *= 2.0**-40
        p[1::4, -1] += 1.0 - 2.0**-40
    return layout(p.astype(args.dtype), args.layout), layout(y, args.layout)


def ece(confidence, correct, bins):
    edges = np.arange(1, bins, dtype=np.float64) / bins
    index = np.searchsorted(edges, confidence, side="right")
    confidence_sum = np.bincount(index, weights=confidence, minlength=bins)
    correct_sum = np.bincount(index, weights=correct, minlength=bins)
    return np.abs(correct_sum - confidence_sum).sum() / len(correct)


def top_k_value(name):
    return int(name.removeprefix("top_k_accuracy_"))


def row_blocks(p):
    rows_per_block = max(1, BATCH_ELEMENTS // p.shape[1])
    for start in range(0, len(p), rows_per_block):
        yield slice(start, min(start + rows_per_block, len(p)))


def direct_reference_ranks(p, y):
    """Zero-based reference ranks under descending score and class ID."""
    ranks = np.empty(len(y), dtype=np.intp)
    columns = np.arange(p.shape[1])
    for block in row_blocks(p):
        labels = y[block]
        values = p[block]
        reference = values[np.arange(len(labels)), labels][:, None]
        outranks = values > reference
        outranks |= (values == reference) & (columns > labels[:, None])
        ranks[block] = np.count_nonzero(outranks, axis=1)
    return ranks


def kahan_deviations(p):
    """Match the native compensated decision for ambiguous rows."""
    total = np.zeros(len(p), dtype=np.float64)
    correction = np.zeros_like(total)
    for column in p.T:
        adjusted = column - correction
        next_total = total + adjusted
        correction = (next_total - total) - adjusted
        total = next_total
    return (total - 1.0) - correction


def validate_numpy_probability(p, y, classes, atol):
    if p.ndim != 2 or p.shape != (len(y), classes) or y.ndim != 1:
        raise ValueError("invalid probability or reference shape")
    if p.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("expected native float32 or float64")
    if y.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise TypeError("expected native int32 or int64")
    if not ((y >= 0).all() and (y < classes).all()):
        raise ValueError("reference outside the class space")
    for block in row_blocks(p):
        values = p[block]
        # Both comparisons are needed: NaN satisfies neither inequality.
        if not ((values >= 0).all() and (values <= 1).all()):
            raise ValueError("probability outside [0, 1]")
        deviations = np.abs(np.sum(values, axis=1, dtype=np.float64) - 1.0)
        # Every nonnegative addition tree has depth at most K. Within 1/4
        # of one the exact sum is below two. The factor 32 also bounds
        # error against the native Kahan deviation, including subtraction.
        use_fast = classes <= 2**24 and 32 * classes * EPSILON <= atol / 2
        ambiguous = deviations > min(atol / 2, 0.25) if use_fast else np.ones(len(values), dtype=bool)
        if ambiguous.any() and (np.abs(kahan_deviations(values[ambiguous])) > atol).any():
            raise ValueError("probability row failed normalization")


def numpy_probability(p, y, metrics, bins, *, direct=False):
    scores = {}
    rows = np.arange(len(y))
    if "log_loss" in metrics:
        p_true = p[rows, y].astype(np.float64, copy=False)
        scores["log_loss"] = -np.log(np.maximum(p_true, EPSILON)).mean()
    if "brier_score" in metrics:
        squared = 0.0
        for block in row_blocks(p):
            residual = p[block].astype(np.float64, copy=True)
            residual[np.arange(len(residual)), y[block]] -= 1.0
            np.square(residual, out=residual)
            squared += residual.sum(dtype=np.float64)
        scores["brier_score"] = squared / len(y)
    top_names = [name for name in metrics if name.startswith("top_k_accuracy_")]
    sorting = not direct and any(top_k_value(name) < p.shape[1] for name in top_names)
    if sorting:
        rank = np.argsort(p, kind="stable", axis=1)[:, ::-1]
    if direct and any(top_k_value(name) < p.shape[1] for name in top_names):
        true_ranks = direct_reference_ranks(p, y)
    if top_names:
        # Sort once and share the ranking. Reversing the stable ascending
        # result gives the higher class ID priority for tied probabilities.
        for name in top_names:
            k = top_k_value(name)
            if k == p.shape[1]:
                scores[name] = 1.0
            elif direct:
                scores[name] = (true_ranks < k).mean()
            else:
                scores[name] = (rank[:, :k] == y[:, None]).any(axis=1).mean()
    if "ece" in metrics:
        if sorting:
            predicted = rank[:, 0]
        else:
            predicted = p.shape[1] - 1 - np.argmax(p[:, ::-1], axis=1)
        scores["ece"] = ece(p[rows, predicted].astype(np.float64), predicted == y, bins)
    return {key: scores[key] for key in metrics}


def sklearn_probability(p, y, metrics, bins):
    p = p.astype(np.float64, copy=False)
    classes = np.arange(p.shape[1])
    scores = {}
    for key in metrics:
        if key == "log_loss":
            scores[key] = sklearn.log_loss(y, p, labels=classes)
        elif key == "brier_score":
            scores[key] = sklearn.brier_score_loss(y, p, labels=classes, scale_by_half=False)
        elif key == "ece":
            scores[key] = numpy_probability(p, y, ("ece",), bins)["ece"]
        else:
            k = top_k_value(key)
            if k == len(classes):
                scores[key] = 1.0
            elif len(classes) == 2:
                # The binary sklearn interface uses one column and its
                # threshold convention assumes a complementary distribution.
                scores[key] = numpy_probability(p, y, (key,), bins)[key]
            else:
                scores[key] = sklearn.top_k_accuracy_score(y, p, k=k, labels=classes)
    return scores


def list_pair(p, y):
    return p.tolist(), y.tolist()


def packed_pair(p, y):
    return np.ascontiguousarray(p), np.ascontiguousarray(y)


def cases_for(args, p, y, metrics, names):
    settings = {
        "num_classes": args.classes,
        "calibration_bins": args.calibration_bins,
        "normalization_atol": args.normalization_atol,
    }
    evaluate = evalrs.evaluate_probabilities

    def numpy_scores():
        return numpy_probability(p, y, metrics, args.calibration_bins)

    def sklearn_scores():
        return sklearn_probability(p, y, metrics, args.calibration_bins)

    cases = {}

    def add(name, run, boundary, checks_scores=True, calls=1):
        if name in names:
            cases[name] = Case(run, boundary, checks_scores, calls)

    def evaluate_ready():
        return evaluate(p, y, metrics, **settings)

    def independent():
        return {
            metric: evaluate(p, y, (metric,), **settings)[metric] for metric in metrics
        }

    def new():
        return evalrs.ProbabilityEvaluator(metrics, **settings)

    def update():
        state = new()
        state.update(p, y)
        return state

    def stream():
        state = new()
        for predictions, references in batches:
            state.update(predictions, references)
        return state.compute(), state

    add("ready", evaluate_ready, "one-shot public API on ready arrays")
    add("independent", independent, "separate one-shot public API calls on ready arrays")
    add("numpy", numpy_scores, "trusted NumPy reductions on ready arrays")
    add("sklearn", sklearn_scores, "independent matched reference calls on ready arrays")

    def direct():
        return numpy_probability(p, y, metrics, args.calibration_bins, direct=True)

    def validated_direct():
        validate_numpy_probability(p, y, args.classes, args.normalization_atol)
        return direct()

    add("numpy-direct", direct, "trusted NumPy reductions using reference rank")
    add(
        "numpy-direct-validated", validated_direct,
        "reference rank with matched shape, dtype, range, label and row-sum checks",
    )
    add("update", update, "fresh evaluator and one validated batch, state alive")
    if "streaming" in names:
        batches = [
            (p[start : start + args.batch_size], y[start : start + args.batch_size])
            for start in range(0, len(y), args.batch_size)
        ]
        add("streaming", stream, "fresh evaluator, ready batches and final scores, state alive")
    if "compute" in names:
        state = update()
        add("compute", state.compute, "finalize populated state and create dict", calls=512)
    if "merge" in names:
        target = update()
        shard = update()

        def merge():
            target.merge(shard)
            return target

        add("merge", merge, "merge into populated state, state remains alive", calls=512)
    add("pack", lambda: packed_pair(p, y), "NumPy contiguous packing proxy", False)
    add(
        "packed-e2e", lambda: evaluate(*packed_pair(p, y), metrics, **settings),
        "NumPy contiguous packing and public API",
    )
    if "ready-list" in names:
        list_inputs = list_pair(p, y)
        add("ready-list", lambda: evaluate(*list_inputs, metrics, **settings), "ready lists and public API")
    add("list-prep", lambda: list_pair(p, y), "two ndarray.tolist() calls", False)
    add("list-e2e", lambda: evaluate(*list_pair(p, y), metrics, **settings), "tolist() and public API")
    return cases


def memory_live_mib():
    if sys.platform == "linux":
        try:
            status = Path("/proc/self/status").read_text()
        except OSError:
            return None
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return None


def memory_for(name):
    command = [sys.executable, __file__, *sys.argv[1:], "--memory-case", name]
    return json.loads(subprocess.check_output(command, text=True))


def latency(case, warmups, repeats):
    for _ in range(warmups):
        for _ in range(case.calls):
            case.run()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        for _ in range(case.calls):
            case.run()
        samples.append((time.perf_counter_ns() - start) / case.calls)
    return samples


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--samples", type=int, default=10_000)
    cli.add_argument("--classes", type=int, default=5)
    cli.add_argument("--batch-size", type=int, default=4096)
    cli.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    cli.add_argument("--layout", choices=("contiguous", "strided", "reversed", "fortran"), default="contiguous")
    cli.add_argument("--profile", choices=("one", "all", "validation"), default="all")
    cli.add_argument(
        "--distribution",
        choices=("broad", "sharp", "softmax", "uniform", "endpoints", "boundary"),
        default="broad",
    )
    cli.add_argument("--calibration-bins", type=int, default=15)
    cli.add_argument("--normalization-atol", type=float, default=DEFAULT_NORMALIZATION_ATOL)
    cli.add_argument("--top-k", type=int, nargs="+")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--warmups", type=int, default=3)
    cli.add_argument("--repeats", type=int, default=7)
    cli.add_argument("--lists", action="store_true")
    cli.add_argument("--skip-memory", action="store_true")
    cli.add_argument("--case", action="append", choices=(
        "ready", "streaming", "update", "compute", "merge", "independent", "numpy",
        "sklearn", "pack", "packed-e2e", "ready-list", "list-prep", "list-e2e",
        "numpy-direct", "numpy-direct-validated",
    ))
    cli.add_argument("--memory-case", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.samples < 2 or args.batch_size < 1 or args.warmups < 0 or args.repeats < 1:
        cli.error("need at least two samples, positive batch size and repeats, and nonnegative warmups")
    if args.classes < 2 or args.calibration_bins < 1:
        cli.error("need at least two classes and positive calibration bins")
    if not 0 <= args.normalization_atol < 1:
        cli.error("normalization_atol must be finite and in [0, 1)")
    args.top_k = args.top_k or [1, min(5, args.classes)]
    if len(set(args.top_k)) != len(args.top_k) or any(not 1 <= k <= args.classes for k in args.top_k):
        cli.error("top-k requires distinct values in 1..classes")

    names = args.case or [
        "ready", "streaming", "update", "compute", "merge", "independent", "numpy",
        "sklearn", "pack", "packed-e2e", "numpy-direct", "numpy-direct-validated",
    ]
    if args.lists:
        names = list(dict.fromkeys([*names, "ready-list", "list-prep", "list-e2e"]))
    return args, names


def main():
    args, names = parse()
    if args.profile == "one":
        metrics = ("log_loss",)
    elif args.profile == "validation":
        metrics = (f"top_k_accuracy_{args.classes}",)
    else:
        metrics = ("log_loss", "brier_score", "ece", *(f"top_k_accuracy_{k}" for k in args.top_k))
    if args.dtype == "float32" or args.distribution == "boundary":
        # scikit-learn may warn at its stricter float64 row tolerance.
        warnings.filterwarnings("ignore", message=r"The y_prob values do not sum to one\.")
    p, y = make_workload(args)

    if args.memory_case:
        case = cases_for(args, p, y, metrics, [args.memory_case])[args.memory_case]
        pre_call_mib = memory_live_mib()
        result = case.run()
        print(json.dumps(dict(pre_call_mib=pre_call_mib, peak_mib=memory_mib(), live_mib=memory_live_mib())))
        del result
        return

    environment = version_info()
    environment["protocol"] = 1
    environment["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(dict(environment=environment, configuration=vars(args), metrics=metrics, rtol=RTOL, atol=ATOL)), flush=True)
    # Generate independent reference scores before any operation is timed.
    expected = cases_for(args, p, y, metrics, ["numpy"])["numpy"].run()
    for name in names:
        case = cases_for(args, p, y, metrics, [name])[name]
        observed = case.run()
        if name == "streaming":
            observed = observed[0]
        if hasattr(observed, "compute") and case.checks_scores:
            observed = observed.compute()
        max_abs_error = None
        if case.checks_scores:
            np.testing.assert_allclose(
                [observed[key] for key in metrics],
                [expected[key] for key in metrics],
                rtol=RTOL, atol=ATOL, err_msg=name,
            )
            max_abs_error = float(max(abs(observed[key] - expected[key]) for key in metrics))
        del observed
        timings = latency(case, args.warmups, args.repeats)
        median = statistics.median(timings)
        sample_rates = None if name in {"compute", "merge"} else args.samples * 1e9 / median
        memory = None if args.skip_memory else memory_for(name)
        print(json.dumps(dict(
            case=name, boundary=case.boundary, samples_ns=timings, calls_per_sample=case.calls,
            median_ns=median, mad_ns=statistics.median(abs(t - median) for t in timings),
            rows_per_second=sample_rates, max_abs_error=max_abs_error, memory=memory,
        )), flush=True)


if __name__ == "__main__":
    main()
