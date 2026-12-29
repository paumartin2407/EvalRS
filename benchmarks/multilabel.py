"""Benchmark ready sparse multilabel inputs, layout preparation, and reference scores."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import os
import platform
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
from scipy import sparse
from sklearn import metrics as sklearn_metrics

from evalrs import _native


METRICS = (
    "hamming_loss",
    "jaccard_samples",
    "subset_accuracy",
    "f1_micro",
    "f1_macro",
    "f1_samples",
)
RTOL = 1e-10
ATOL = 1e-12
DENSE_LIMIT = 2_000_000  # Indicator cells per side.
PRESETS = {
    # samples, classes, active labels per non-forced-empty row, overlap, distribution, batch size
    "compatibility": (1000, 100, 4.0, 0.6, "uniform", 128),
    "imbalanced": (20000, 1000, 6.0, 0.5, "imbalanced", 1024),
    "wide": (10000, 200000, 4.0, 0.7, "uniform", 512),
}
NESTED_SCENARIOS = (
    "nested-preparation",
    "csr-preparation",
    "dense-preparation",
    "evalrs-one-shot",
    "evalrs-streaming",
    "sklearn-csr",
    "fused-csr",
    "sklearn-dense",
)
FLAT_SCENARIOS = (
    "flat-preparation",
    "nested-batch-preparation",
    "flat-batch-preparation",
    "evalrs-flat-one-shot",
    "evalrs-flat-streaming",
    "evalrs-nested-e2e-one-shot",
    "evalrs-nested-e2e-streaming",
    "evalrs-flat-e2e-one-shot",
    "evalrs-flat-e2e-streaming",
)
PROBE_SCENARIOS = ("row-conversion-probe", "row-conversion-probe-streaming")
SCENARIOS = NESTED_SCENARIOS + FLAT_SCENARIOS + PROBE_SCENARIOS


@dataclass(frozen=True)
class FlatRows:
    indices: np.ndarray
    offsets: np.ndarray

    def nested(self):
        values = self.indices.tolist()
        offsets = self.offsets.tolist()
        return [values[start:end] for start, end in zip(offsets, offsets[1:])]

    def packed(self):
        return self.indices.tolist(), self.offsets.tolist()

    def packed_batch(self, start, end):
        base, limit = self.offsets[start], self.offsets[end]
        return self.indices[base:limit].tolist(), (self.offsets[start:end + 1] - base).tolist()

    def csr(self, shape):
        ones = np.ones(self.indices.size, dtype=np.int8)
        return sparse.csr_matrix((ones, self.indices, self.offsets), shape=shape)

    def dense(self, shape):
        matrix = np.zeros(shape, dtype=np.int8)
        row_ids = np.repeat(np.arange(shape[0]), np.diff(self.offsets))
        matrix[row_ids, self.indices] = 1
        return matrix


@dataclass(frozen=True)
class Workload:
    predictions: FlatRows
    references: FlatRows
    shape: tuple[int, int]
    shared_count: int

    def nested(self):
        return self.predictions.nested(), self.references.nested()

    def nested_batches(self, batch_size):
        return batch_rows(*self.nested(), batch_size)

    def packed(self):
        return (*self.predictions.packed(), *self.references.packed())

    def packed_batches(self, batch_size):
        return [
            (*self.predictions.packed_batch(start, end), *self.references.packed_batch(start, end))
            for start, end in batch_bounds(self.shape[0], batch_size)
        ]

    def csr(self):
        return self.predictions.csr(self.shape), self.references.csr(self.shape)

    def dense(self):
        return self.predictions.dense(self.shape), self.references.dense(self.shape)


def draw_labels(rng, count, classes, distribution, excluded):
    labels = set()
    head = max(1, classes // 10)
    while len(labels) < count:
        if distribution == "uniform":
            candidate = int(rng.integers(classes))
        elif rng.random() < 0.8:
            candidate = int(rng.integers(head))
        else:
            candidate = int(rng.integers(head, classes))
        if candidate not in excluded:
            labels.add(candidate)
    return labels


def generate(args):
    rng = np.random.default_rng(args.seed)
    rates = args.active_labels
    if getattr(args, "row_skew", False):
        # Ten percent of rows account for most active entries at the same target mean.
        rates = np.where(rng.random(args.samples) < 0.1, 8 * rates, (2 / 9) * rates)
    sizes = rng.poisson(rates, size=(2, args.samples))
    np.minimum(sizes, args.classes // 2, out=sizes)
    sizes[:, rng.random(args.samples) < args.empty_rate] = 0

    prediction_ids, reference_ids = [], []
    prediction_offsets, reference_offsets = [0], [0]
    shared_count = 0
    for prediction_size, reference_size in zip(*sizes):
        reference_set = draw_labels(rng, reference_size, args.classes, args.distribution, ())
        reference = sorted(reference_set)
        common = int(rng.binomial(min(prediction_size, reference_size), args.overlap))
        shared = rng.choice(reference, size=common, replace=False).tolist() if common else []
        extra = draw_labels(
            rng, prediction_size - common, args.classes, args.distribution, reference_set
        )
        prediction_ids.extend(sorted((*shared, *extra)))
        reference_ids.extend(reference)
        prediction_offsets.append(len(prediction_ids))
        reference_offsets.append(len(reference_ids))
        shared_count += common

    return Workload(
        FlatRows(np.array(prediction_ids, dtype=np.int32), np.array(prediction_offsets)),
        FlatRows(np.array(reference_ids, dtype=np.int32), np.array(reference_offsets)),
        (args.samples, args.classes),
        shared_count,
    )


def divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def set_reference(predictions, references, classes):
    """Independent oracle using Python set operations and class-level counters."""
    prediction_support, reference_support, true_positives = Counter(), Counter(), Counter()
    matches = differing = total_predicted = total_reference = 0
    jaccard_sum = f1_sum = 0.0
    for pred_row, ref_row in zip(predictions, references, strict=True):
        pred, ref = set(pred_row), set(ref_row)
        common = pred & ref
        prediction_support.update(pred)
        reference_support.update(ref)
        true_positives.update(common)
        total_predicted += len(pred)
        total_reference += len(ref)
        differing += len(pred ^ ref)
        matches += pred == ref
        jaccard_sum += divide(len(common), len(pred | ref))
        f1_sum += divide(2 * len(common), len(pred) + len(ref))
    samples = len(references)
    macro_sum = sum(
        divide(2 * true, prediction_support[label] + reference_support[label])
        for label, true in true_positives.items()
    )
    return {
        "hamming_loss": divide(differing, samples * classes),
        "jaccard_samples": divide(jaccard_sum, samples),
        "subset_accuracy": divide(matches, samples),
        "f1_micro": divide(2 * sum(true_positives.values()), total_predicted + total_reference),
        "f1_macro": divide(macro_sum, classes),
        "f1_samples": divide(f1_sum, samples),
    }


def sklearn_scores(predictions, references, macro_labels):
    # Both indicator layouts include every configured column. The scorer sees
    # references first and every undefined sample-level ratio is zero.
    return {
        "hamming_loss": sklearn_metrics.hamming_loss(references, predictions),
        "jaccard_samples": sklearn_metrics.jaccard_score(
            references, predictions, average="samples", zero_division=0
        ),
        "subset_accuracy": sklearn_metrics.accuracy_score(references, predictions),
        "f1_micro": sklearn_metrics.f1_score(
            references, predictions, average="micro", zero_division=0
        ),
        "f1_macro": sklearn_metrics.f1_score(
            references, predictions, labels=macro_labels, average="macro", zero_division=0
        ),
        "f1_samples": sklearn_metrics.f1_score(
            references, predictions, average="samples", zero_division=0
        ),
    }


def fused_csr_scores(predictions, references):
    """Score ready, shape-matched binary CSR with unique indices and no stored zeros."""
    samples, classes = predictions.shape
    shared = predictions.multiply(references).tocsr()
    predicted_rows = np.diff(predictions.indptr)
    reference_rows = np.diff(references.indptr)
    shared_rows = np.diff(shared.indptr)
    row_sizes = np.add(predicted_rows, reference_rows, dtype=np.int64)
    differences = (predicted_rows - shared_rows) + (reference_rows - shared_rows).astype(np.int64)
    class_sizes = np.bincount(predictions.indices, minlength=classes) + np.bincount(
        references.indices, minlength=classes
    )
    class_shared = np.bincount(shared.indices, minlength=classes)

    def safe_ratios(numerators, denominators):
        return np.divide(
            numerators, denominators, out=np.zeros(len(numerators)), where=denominators != 0
        )

    return {
        "hamming_loss": divide(int(differences.sum()), samples * classes),
        "jaccard_samples": divide(safe_ratios(shared_rows, row_sizes - shared_rows).sum(), samples),
        "subset_accuracy": divide(int(np.count_nonzero(differences == 0)), samples),
        "f1_micro": divide(2 * shared.nnz, predictions.nnz + references.nnz),
        "f1_macro": divide(safe_ratios(2 * class_shared, class_sizes).sum(), classes),
        "f1_samples": divide(safe_ratios(2.0 * shared_rows, row_sizes).sum(), samples),
    }


def evalrs_one_shot(predictions, references, classes):
    return _native.evaluate_multilabel(
        predictions=predictions, references=references, metrics=METRICS, num_classes=classes
    )


def evalrs_streaming(batches, classes):
    evaluator = _native.MultilabelEvaluator(METRICS, num_classes=classes)
    for predictions, references in batches:
        evaluator.update(predictions=predictions, references=references)
    return evaluator.compute()


def evalrs_flat_one_shot(rows, classes):
    return _native.evaluate_multilabel_sparse(*rows, metrics=METRICS, num_classes=classes)


def evalrs_flat_streaming(batches, classes):
    evaluator = _native.MultilabelEvaluator(METRICS, num_classes=classes)
    for batch in batches:
        evaluator.update_sparse(*batch)
    return evaluator.compute()


def batch_bounds(samples, batch_size):
    for start in range(0, samples, batch_size):
        yield start, min(start + batch_size, samples)


def batch_rows(predictions, references, batch_size):
    return [
        (predictions[start:end], references[start:end])
        for start, end in batch_bounds(len(predictions), batch_size)
    ]


def conversion_streaming(batches, convert):
    for predictions, references in batches:
        convert(predictions, references)


def prepare(scenario, workload, args):
    if scenario == "nested-preparation":
        return workload.nested
    if scenario == "csr-preparation":
        return workload.csr
    if scenario == "dense-preparation":
        return workload.dense
    if scenario == "flat-preparation":
        return workload.packed
    if scenario == "nested-batch-preparation":
        return lambda: workload.nested_batches(args.batch_size)
    if scenario == "flat-batch-preparation":
        return lambda: workload.packed_batches(args.batch_size)
    if scenario == "evalrs-flat-one-shot":
        rows = workload.packed()
        return lambda: evalrs_flat_one_shot(rows, args.classes)
    if scenario == "evalrs-flat-streaming":
        batches = workload.packed_batches(args.batch_size)
        return lambda: evalrs_flat_streaming(batches, args.classes)
    if scenario == "evalrs-nested-e2e-one-shot":
        return lambda: evalrs_one_shot(*workload.nested(), args.classes)
    if scenario == "evalrs-nested-e2e-streaming":
        return lambda: evalrs_streaming(workload.nested_batches(args.batch_size), args.classes)
    if scenario == "evalrs-flat-e2e-one-shot":
        return lambda: evalrs_flat_one_shot(workload.packed(), args.classes)
    if scenario == "evalrs-flat-e2e-streaming":
        return lambda: evalrs_flat_streaming(workload.packed_batches(args.batch_size), args.classes)
    if scenario == "fused-csr":
        predictions, references = workload.csr()
        return lambda: fused_csr_scores(predictions, references)
    if scenario in ("sklearn-csr", "sklearn-dense"):
        predictions, references = workload.csr() if scenario == "sklearn-csr" else workload.dense()
        macro_labels = np.arange(args.classes, dtype=np.int32)
        return lambda: sklearn_scores(predictions, references, macro_labels)

    predictions, references = workload.nested()
    if scenario == "evalrs-one-shot":
        return lambda: evalrs_one_shot(predictions, references, args.classes)
    if scenario == "row-conversion-probe":
        convert = _native._benchmark_multilabel_row_conversion
        return lambda: convert(predictions, references)
    batches = batch_rows(predictions, references, args.batch_size)
    if scenario == "row-conversion-probe-streaming":
        convert = _native._benchmark_multilabel_row_conversion
        return lambda: conversion_streaming(batches, convert)
    return lambda: evalrs_streaming(batches, args.classes)


def verify(workload, args):
    expected = set_reference(*workload.nested(), args.classes)
    scenarios = ["evalrs-one-shot", "evalrs-streaming", "sklearn-csr", "fused-csr", "sklearn-dense"]
    if hasattr(_native, "evaluate_multilabel_sparse"):
        scenarios.extend((
            "evalrs-flat-one-shot",
            "evalrs-flat-streaming",
            "evalrs-nested-e2e-one-shot",
            "evalrs-nested-e2e-streaming",
            "evalrs-flat-e2e-one-shot",
            "evalrs-flat-e2e-streaming",
        ))
    for scenario in scenarios:
        if scenario == "sklearn-dense" and args.samples * args.classes > DENSE_LIMIT:
            continue
        actual = prepare(scenario, workload, args)()
        np.testing.assert_allclose(
            [actual[metric] for metric in METRICS],
            [expected[metric] for metric in METRICS],
            rtol=RTOL,
            atol=ATOL,
            err_msg=scenario,
        )
    return expected


def peak_rss():
    if sys.platform == "linux":
        try:
            with open("/proc/self/status", encoding="utf-8") as status:
                for line in status:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) / 1024
        except OSError:
            return None
    if sys.platform == "darwin":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    return None


def memory_subprocess(scenario, args):
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", scenario]
    for key in ("samples", "classes", "active_labels", "overlap", "distribution", "batch_size",
                "empty_rate", "seed"):
        command.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def median_seconds(run, args):
    for _ in range(args.warmups):
        run()
    latencies = []
    for _ in range(args.repeats):
        start = time.perf_counter_ns()
        result = run()
        latencies.append(time.perf_counter_ns() - start)
        del result
    return statistics.median(latencies) / 1e9


def describe(workload, args):
    pred_nnz = workload.predictions.indices.size
    ref_nnz = workload.references.indices.size
    both_empty = np.count_nonzero(
        (np.diff(workload.predictions.offsets) == 0) & (np.diff(workload.references.offsets) == 0)
    )
    overlap = divide(workload.shared_count, pred_nnz + ref_nnz - workload.shared_count)
    print(
        f"samples={args.samples:,} classes={args.classes:,} seed={args.seed} "
        f"distribution={args.distribution} overlap_setting={args.overlap:g} "
        f"global_jaccard={overlap:.4f} active_labels_setting={args.active_labels:g} "
        f"mean_prediction_labels={pred_nnz / args.samples:.3f} "
        f"mean_reference_labels={ref_nnz / args.samples:.3f} "
        f"empty_rate_setting={args.empty_rate:g} both_empty_rows={both_empty:,}"
    )
    print(f"batch_size={args.batch_size:,} warmups={args.warmups} repeats={args.repeats}")
    print(f"platform={platform.platform()} cpu={cpu_name()} Python={platform.python_version()}")
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else "unavailable"
    thread_vars = (
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS",
        "EVALRS_MULTILABEL_MIN_ROWS", "EVALRS_MULTILABEL_REDUCTION", "EVALRS_MULTILABEL_BALANCE",
    )
    threads = " ".join(f"{key}={os.getenv(key, 'unset')}" for key in thread_vars)
    print(f"affinity={affinity} {threads}")
    print(" ".join(f"{package}={version(package)}" for package in
                   ("evalrs", "numpy", "scipy", "scikit-learn")))
    runner_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    extension_sha256 = hashlib.sha256(Path(_native.__file__).read_bytes()).hexdigest()
    print(f"protocol=2 runner_sha256={runner_sha256} extension_sha256={extension_sha256}")
    if command := shutil.which("rustc"):
        toolchain = subprocess.run([command, "--version"], capture_output=True, text=True)
        print(toolchain.stdout.strip() or "Rust toolchain unavailable")


def cpu_name():
    if sys.platform == "linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
                for line in cpuinfo:
                    if line.startswith("model name"):
                        return line.partition(":")[2].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="compatibility")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--classes", type=int)
    parser.add_argument("--active-labels", type=float)
    parser.add_argument("--overlap", type=float)
    parser.add_argument("--distribution", choices=("uniform", "imbalanced"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--empty-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scenario", choices=SCENARIOS, action="append")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--worker", choices=SCENARIOS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    for field, value in zip(
        ("samples", "classes", "active_labels", "overlap", "distribution", "batch_size"),
        PRESETS[args.preset],
        strict=True,
    ):
        if getattr(args, field) is None:
            setattr(args, field, value)
    if args.samples < 1 or args.batch_size < 1 or not 2 <= args.classes <= (2**31 - 1):
        parser.error("samples and batch size must be positive, with between 2 and 2^31 - 1 classes")
    if not 0 <= args.active_labels <= args.classes / 2:
        parser.error("active labels must be between zero and half the class count")
    if not 0 <= args.overlap <= 1 or not 0 <= args.empty_rate <= 1:
        parser.error("overlap and empty rate must be in [0, 1]")
    if args.seed < 0 or args.warmups < 0 or args.repeats < 2:
        parser.error("seed and warmups must be nonnegative and repeats must be at least two")
    if args.worker:
        args.scenario = [args.worker]
    if args.scenario and set(args.scenario).intersection(PROBE_SCENARIOS) and not hasattr(
        _native, "_benchmark_multilabel_row_conversion"
    ):
        parser.error("row-conversion-probe requires the optional instrumented build in multilabel.md")
    if not args.scenario:
        args.scenario = NESTED_SCENARIOS
        if hasattr(_native, "evaluate_multilabel_sparse"):
            args.scenario += FLAT_SCENARIOS
    elif any("flat" in item for item in args.scenario) and not hasattr(
        _native, "evaluate_multilabel_sparse"
    ):
        parser.error("flat scenarios require a build with the EvalRS sparse input adapter")
    if args.samples * args.classes > DENSE_LIMIT:
        args.scenario = [item for item in args.scenario if item not in (
            "dense-preparation", "sklearn-dense"
        )]
        if not args.scenario:
            parser.error(f"dense scenarios are limited to {DENSE_LIMIT:,} cells per side")
    return args


def main():
    args = parse_args()
    workload = generate(args)
    if args.worker:
        prepare(args.worker, workload, args)()
        print(json.dumps(peak_rss()))
        return

    describe(workload, args)
    scores = verify(workload, args)
    print(f"all six scores agreed (rtol={RTOL:g}, atol={ATOL:g}): {scores}")
    if args.check_only:
        return
    if args.samples * args.classes > DENSE_LIMIT:
        print(f"dense scenarios omitted above {DENSE_LIMIT:,} cells per side")
    print("scenario                          mode         batch   median ms     samples/s   peak RSS MiB")
    for scenario in args.scenario:
        run = prepare(scenario, workload, args)
        seconds = median_seconds(run, args)
        del run
        peak = memory_subprocess(scenario, args)
        peak_text = "n/a" if peak is None else f"{peak:.1f}"
        mode = "streaming" if scenario.startswith("evalrs") and scenario.endswith("streaming") else (
            "conversion" if scenario.endswith("preparation") or scenario in PROBE_SCENARIOS
            else "one-shot"
        )
        batch = f"{args.batch_size:,}" if (
            scenario.endswith("streaming") or scenario.endswith("batch-preparation")
        ) else "-"
        print(f"{scenario:33} {mode:11} {batch:>6} {seconds*1000:11.3f} "
              f"{args.samples/seconds:13,.0f} {peak_text:>14}")


if __name__ == "__main__":
    main()
