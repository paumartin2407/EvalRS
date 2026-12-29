"""Benchmark multiclass evaluation with shared inputs and metric semantics."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np
from sklearn import metrics as sklearn_metrics

import evalrs


MACRO = ("precision_macro", "recall_macro", "f1_macro")
PROFILES = {
    "one": ("accuracy",),
    "weighted-recall": ("recall_weighted",),
    "cached": ("accuracy", "recall_weighted"),
    "macro": MACRO,
    "all": (
        "accuracy",
        *MACRO,
        "balanced_accuracy",
        "mcc",
        "cohen_kappa",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    ),
}
MATCH_METRICS = frozenset(PROFILES["cached"])
PRESETS = {
    "small": (1_000, 10, 128),
    "medium": (100_000, 100, 10_000),
    "large": (10_000_000, 1_000, 100_000),
}
PRF_FUNCTIONS = {
    "precision": sklearn_metrics.precision_score,
    "recall": sklearn_metrics.recall_score,
    "f1": sklearn_metrics.f1_score,
}
RTOL = 1e-10
ATOL = 1e-12


@dataclass(frozen=True)
class Case:
    name: str
    mode: str
    boundary: str
    run: Callable[[], object]


def labels(samples: int, classes: int, seed: int, distribution: str):
    rng = np.random.default_rng(seed)
    predictions = rng.integers(classes, size=samples, dtype=np.int32)
    references = rng.integers(classes, size=samples, dtype=np.int32)
    if distribution == "imbalanced":
        # Mix a 90% point mass on class 0 with the original uniform draw.
        predictions[rng.random(samples) < 0.9] = 0
        references[rng.random(samples) < 0.9] = 0
    return predictions, references


def sklearn_scores(predictions, references, requested, observed, *, grouped, defined_mcc):
    scores = {}
    if grouped and any(name.endswith(("_macro", "_weighted")) for name in requested):
        precision, recall, f1, support = sklearn_metrics.precision_recall_fscore_support(
            references, predictions, labels=observed, average=None, zero_division=0
        )
        per_class = dict(zip(PRF_FUNCTIONS, (precision, recall, f1)))
    for name in requested:
        if name.endswith(("_macro", "_weighted")):
            metric, average = name.rsplit("_", 1)
            if grouped:
                values = per_class[metric]
                scores[name] = (
                    np.mean(values) if average == "macro" else np.average(values, weights=support)
                )
            else:
                scores[name] = PRF_FUNCTIONS[metric](
                    references, predictions, labels=observed, average=average, zero_division=0
                )
        elif name == "accuracy":
            scores[name] = sklearn_metrics.accuracy_score(references, predictions)
        elif name == "balanced_accuracy":
            scores[name] = sklearn_metrics.balanced_accuracy_score(
                references, predictions, adjusted=False
            )
        elif name == "mcc":
            # A constant prediction or reference makes MCC undefined.
            scores[name] = (
                sklearn_metrics.matthews_corrcoef(references, predictions) if defined_mcc else 0.0
            )
        elif name == "cohen_kappa":
            # A union with one label has zero expected disagreement.
            if len(observed) == 1:
                scores[name] = 0.0
            else:
                scores[name] = sklearn_metrics.cohen_kappa_score(
                    references, predictions, labels=observed, weights=None
                )
    return scores


def _divide(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )


def score_counts(predicted, support, true_positives, total, requested):
    observed = (predicted + support) != 0
    precision = _divide(true_positives, predicted)
    recall = _divide(true_positives, support)
    f1 = _divide(2 * true_positives, predicted + support)
    computed = {
        "precision_macro": np.mean(precision[observed]),
        "recall_macro": np.mean(recall[observed]),
        "f1_macro": np.mean(f1[observed]),
    }
    if requested == PROFILES["all"]:
        correct = int(np.sum(true_positives))
        accuracy = correct / total
        predicted_float = predicted.astype(np.float64)
        support_float = support.astype(np.float64)
        expected_matches = float(np.dot(predicted_float, support_float))
        covariance = correct * total - expected_matches
        chance_disagreement = total * total - expected_matches
        pred_variance = np.dot(predicted_float, total - predicted_float)
        ref_variance = np.dot(support_float, total - support_float)
        mcc_denominator = np.sqrt(pred_variance * ref_variance)
        computed.update(
            accuracy=accuracy,
            balanced_accuracy=np.mean(recall[support != 0]),
            mcc=covariance / mcc_denominator if mcc_denominator else 0.0,
            cohen_kappa=covariance / chance_disagreement if chance_disagreement else 0.0,
            precision_weighted=np.dot(support_float, precision) / total,
            recall_weighted=accuracy,
            f1_weighted=np.dot(support_float, f1) / total,
        )
    return {name: computed[name] for name in requested}


def fused_numpy(batches, classes, requested):
    if MATCH_METRICS.issuperset(requested):
        correct = sum(np.count_nonzero(pred == ref) for pred, ref in batches)
        total = sum(len(ref) for _, ref in batches)
        return dict.fromkeys(requested, correct / total if total else 0.0)

    total = 0
    counts = None
    for predictions, references in batches:
        matches = predictions == references
        total += len(references)
        batch_counts = (
            np.bincount(predictions, minlength=classes),
            np.bincount(references, minlength=classes),
            np.bincount(references[matches], minlength=classes),
        )
        if counts is None:
            counts = batch_counts
        else:
            for accumulated, additional in zip(counts, batch_counts):
                accumulated += additional
    return score_counts(*counts, total, requested)


def _strided(values):
    storage = np.empty(2 * len(values), dtype=values.dtype)
    result = storage[::2]
    result[:] = values
    return result


def _batches(predictions, references, batch_size):
    return tuple(
        (predictions[start : start + batch_size], references[start : start + batch_size])
        for start in range(0, len(predictions), batch_size)
    )


def _stream_evalrs(pairs, classes, requested, *, convert=False):
    evaluator = evalrs.Evaluator(metrics=requested, num_classes=classes)
    for predictions, references in pairs:
        if convert:
            predictions, references = predictions.tolist(), references.tolist()
        evaluator.update(predictions=predictions, references=references)
    return evaluator.compute()


def make_case(name, mode, predictions, references, classes, requested, batch_size):
    if mode == "preparation":
        return Case(
            name,
            mode,
            "two ndarray.tolist() calls",
            lambda: (predictions.tolist(), references.tolist()),
        )

    if name.startswith("sklearn-"):
        observed = None
        defined_mcc = False
        if any(
            name.endswith(("_macro", "_weighted")) or name in ("mcc", "cohen_kappa")
            for name in requested
        ):
            predicted = np.bincount(predictions, minlength=classes)
            support = np.bincount(references, minlength=classes)
            observed = np.flatnonzero(predicted + support)
            defined_mcc = np.count_nonzero(predicted) > 1 and np.count_nonzero(support) > 1
        boundary = "ready int32 arrays"
        if observed is not None:
            boundary += ", precomputed label metadata"
        return Case(
            name,
            mode,
            boundary,
            lambda: sklearn_scores(
                predictions,
                references,
                requested,
                observed,
                grouped=name == "sklearn-grouped",
                defined_mcc=defined_mcc,
            ),
        )

    fused_counts = name == "fused-numpy" and not MATCH_METRICS.issuperset(requested)
    if name == "evalrs-numpy-int64" or fused_counts:
        predictions, references = predictions.astype(np.int64), references.astype(np.int64)
    elif name == "evalrs-numpy-copy-i32":
        predictions, references = _strided(predictions), _strided(references)

    convert = name == "evalrs-list-e2e"
    if mode == "streaming":
        batches = _batches(predictions, references, batch_size)
        if name == "fused-numpy":
            operation = lambda: fused_numpy(batches, classes, requested)
            boundary = (
                "ready int64 batch views, trusted labels, accumulate counts, score"
                if fused_counts
                else "ready int32 batch views, trusted labels, count matching pairs, score"
            )
        else:
            if name == "evalrs-list":
                batches = tuple((p.tolist(), r.tolist()) for p, r in batches)
            operation = lambda: _stream_evalrs(batches, classes, requested, convert=convert)
            boundary = "fresh evaluator, ready batches, update, compute"
            if convert:
                boundary = "fresh evaluator, tolist() on each batch, update, compute"
            elif name == "evalrs-numpy-copy-i32":
                boundary = "fresh evaluator, strided views copied by adapter, update, compute"
        return Case(name, mode, boundary, operation)

    if name == "fused-numpy":
        boundary = (
            "ready int64 arrays, trusted labels, compute shared counts and score"
            if fused_counts
            else "ready int32 arrays, trusted labels, count matching pairs, score"
        )
        return Case(
            name,
            mode,
            boundary,
            lambda: fused_numpy(((predictions, references),), classes, requested),
        )

    if name == "evalrs-list":
        predictions, references = predictions.tolist(), references.tolist()

    def evaluate():
        if convert:
            p, r = predictions.tolist(), references.tolist()
        else:
            p, r = predictions, references
        return evalrs.evaluate(
            predictions=p, references=r, metrics=requested, num_classes=classes
        )

    boundary = "ready inputs, evaluate"
    if convert:
        boundary = "tolist() of both arrays, evaluate"
    elif name == "evalrs-numpy-copy-i32":
        boundary = "ready strided views copied by adapter, evaluate"
    return Case(name, mode, boundary, evaluate)


def scenarios(mode):
    common = (
        "fused-numpy",
        "evalrs-list",
        "evalrs-list-e2e",
        "evalrs-numpy-int32",
        "evalrs-numpy-int64",
        "evalrs-numpy-copy-i32",
    )
    if mode in ("both", "one-shot"):
        for name in ("sklearn-independent", "sklearn-grouped", *common):
            yield "one-shot", name
    if mode in ("both", "streaming"):
        for name in common:
            yield "streaming", name
    yield "preparation", "tolist-pair"


def check_result(case, result, expected, requested, predictions, references):
    if case.mode == "preparation":
        for converted, source in zip(result, (predictions, references)):
            np.testing.assert_array_equal(converted, source)
        return
    if tuple(result) != requested:
        raise AssertionError(f"{case.name}: requested keys {requested} but got {tuple(result)}")
    np.testing.assert_allclose(
        list(result.values()),
        list(expected.values()),
        rtol=RTOL,
        atol=ATOL,
        err_msg=f"{case.mode}/{case.name}",
    )


def median_time_ns(operation, warmups, repeats):
    for _ in range(warmups):
        operation()
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = operation()
        elapsed.append(time.perf_counter_ns() - start)
        del result
    return statistics.median(elapsed)


def memory_mib():
    if sys.platform == "linux":
        try:
            status = Path("/proc/self/status").read_text()
        except OSError:
            return None
        for line in status.splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
        return None

    if sys.platform != "darwin":
        return None
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def isolated_peak(mode, name):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        *sys.argv[1:],
        "--memory-case",
        f"{mode}/{name}",
    ]
    return json.loads(subprocess.check_output(command, text=True))


def version_info():
    rustc = shutil.which("rustc")
    rust_version = None
    if rustc is not None:
        output = subprocess.run([rustc, "--version"], capture_output=True, text=True, check=False)
        if output.returncode == 0:
            rust_version = output.stdout.strip()
    processor = platform.processor()
    if not processor and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            field, _, value = line.partition(":")
            if field.strip() == "model name":
                processor = value.strip()
                break
    return {
        "protocol": 2,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "extension_sha256": hashlib.sha256(Path(evalrs._native.__file__).read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "cpu": processor or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "python": platform.python_version(),
        "rust": rust_version,
        "evalrs": evalrs.__version__,
        "numpy": np.__version__,
        "scipy": importlib.metadata.version("scipy"),
        "scikit-learn": importlib.metadata.version("scikit-learn"),
        "thread_settings": {
            name: os.environ.get(name)
            for name in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "EVALRS_PARALLEL_MIN_SAMPLES", "RAYON_NUM_THREADS",
            )
        },
    }


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="small", choices=PRESETS)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--classes", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--distribution", choices=("uniform", "imbalanced"), default="uniform")
    parser.add_argument("--profile", choices=PROFILES, default="all")
    parser.add_argument("--mode", choices=("both", "one-shot", "streaming"), default="both")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--check-only", action="store_true", help="check numerical agreement without timing"
    )
    parser.add_argument("--memory-case", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    for key, default in zip(("samples", "classes", "batch_size"), PRESETS[args.preset]):
        if getattr(args, key) is None:
            setattr(args, key, default)
    if args.samples < 1 or args.batch_size < 1:
        parser.error("samples and batch size must be positive")
    if not 2 <= args.classes <= np.iinfo(np.int32).max:
        parser.error("classes must be between 2 and the maximum int32 value")
    if args.seed < 0 or args.warmups < 0 or args.repeats < 1:
        parser.error("seed and warmups must be nonnegative and repeats must be positive")
    return args


def main():
    args = parse_args()
    requested = PROFILES[args.profile]
    predictions, references = labels(args.samples, args.classes, args.seed, args.distribution)

    # scikit-learn still computes the agreed reference-supported mean in this case.
    warnings.filterwarnings("ignore", "y_pred contains classes not in y_true", UserWarning)
    if args.memory_case:
        mode, name = args.memory_case.split("/", 1)
        case = make_case(
            name, mode, predictions, references, args.classes, requested, args.batch_size
        )
        result = case.run()
        print(json.dumps(memory_mib()))
        return

    workload = {
        "samples": args.samples,
        "classes": args.classes,
        "distribution": args.distribution,
        "seed": args.seed,
        "profile": args.profile,
        "metrics": requested,
        "mode": args.mode,
        "batch_size": args.batch_size,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "rtol": RTOL,
        "atol": ATOL,
    }
    print(json.dumps({"environment": version_info(), "workload": workload}), flush=True)

    # Compare against a grouped reference even for streaming-only invocations.
    reference_case = make_case(
        "sklearn-grouped",
        "one-shot",
        predictions,
        references,
        args.classes,
        requested,
        args.batch_size,
    )
    expected = reference_case.run()
    print("mode\tpath\tbatch_size\tmedian_ms\tsamples_per_s\tpeak_RSS_MiB\tboundary")

    for mode, name in scenarios(args.mode):
        case = make_case(
            name, mode, predictions, references, args.classes, requested, args.batch_size
        )
        check_result(case, case.run(), expected, requested, predictions, references)
        if args.check_only:
            continue
        elapsed = median_time_ns(case.run, args.warmups, args.repeats)
        peak = isolated_peak(mode, name)
        peak_text = f"{peak:.2f}" if peak is not None else "unavailable"
        batch = min(args.batch_size, args.samples) if mode == "streaming" else "-"
        print(
            f"{mode}\t{name}\t{batch}\t{elapsed / 1e6:.6f}\t"
            f"{args.samples * 1e9 / elapsed:.0f}\t{peak_text}\t{case.boundary}",
            flush=True,
        )
        del case
    print("Agreement checks passed.", flush=True)


if __name__ == "__main__":
    main()
