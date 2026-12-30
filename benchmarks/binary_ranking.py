"""Exact binary ranking benchmarks on prepared inputs and release wheels."""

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

import numpy as np
from sklearn import metrics as sklearn

import evalrs

from classification import memory_mib, version_info

METRICS = ("roc_auc", "average_precision")


def inputs(args):
    rng = np.random.default_rng(args.seed)
    scores = rng.standard_normal(args.samples)
    references = (rng.random(args.samples) < args.positive_rate).astype(np.int32)
    references[:2] = (1, 0)
    if args.distinct:
        scores = rng.integers(args.distinct, size=args.samples)
    scores = scores.astype(args.dtype)
    if args.order == "sorted":
        order = np.argsort(scores)
        scores, references = scores[order], references[order]
    if args.layout == "strided":
        packed = scores
        scores = np.empty(2 * len(packed), dtype=packed.dtype)[::2]
        scores[:] = packed
    return scores, references


def numpy_scores(scores, references, metrics):
    # Tied rows are scored as a group, so their sort stability is immaterial.
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    sizes = np.diff(starts, append=len(scores))
    group_pos = np.add.reduceat(references[order], starts, dtype=np.int64)
    group_neg = sizes - group_pos
    pos = np.cumsum(group_pos)
    neg = np.cumsum(group_neg)
    total_pos, total_neg = int(pos[-1]), int(neg[-1])
    result = {}
    if "roc_auc" in metrics:
        # Use floating-point weights here and integer group counts. The
        # production engine accumulates doubled pair counts as integers.
        credit = group_pos * (total_neg - neg + 0.5 * group_neg)
        result["roc_auc"] = credit.sum() / (total_pos * total_neg)
    if "average_precision" in metrics:
        result["average_precision"] = np.dot(group_pos, pos / (pos + neg)) / total_pos
    return result


def live_memory_mib():
    if sys.platform == "linux":
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return None


@dataclass(frozen=True)
class Case:
    prepare: Callable[[], Callable[[], object]]
    boundary: str
    scoring: bool = True


def make_case(name, scores, references, metrics, batch_size):
    def direct():
        return evalrs.evaluate_binary_scores(scores, references, metrics)

    def state_for(scores, references):
        state = evalrs.BinaryRankingEvaluator(metrics)
        state.update(scores, references)
        return state

    def stream():
        state = evalrs.BinaryRankingEvaluator(metrics)
        for scores, references in batches:
            state.update(scores, references)
        return state.compute(), state

    def merge_setup():
        mid = len(scores) // 2
        head = state_for(scores[:mid], references[:mid])
        tail = state_for(scores[mid:], references[mid:])

        def merge():
            head.merge(tail)
            return head

        return merge

    if name == "ready":
        return Case(lambda: direct, "public one-shot on ready array inputs")
    if name == "independent":
        return Case(
            lambda: lambda: {
                metric: evalrs.evaluate_binary_scores(scores, references, [metric])[metric]
                for metric in metrics
            },
            "independent EvalRS API call per requested metric",
        )
    if name == "numpy":
        return Case(
            lambda: lambda: numpy_scores(scores, references, metrics),
            "trusted NumPy shared argsort, tie groups, and score reduction",
        )
    if name == "sklearn":
        methods = {"roc_auc": sklearn.roc_auc_score, "average_precision": sklearn.average_precision_score}

        def sklearn_scores():
            # Match EvalRS's score width and the AP reduction precision.
            widened = scores.astype(np.float64, copy=False)
            return {metric: methods[metric](references, widened) for metric in metrics}

        return Case(
            lambda: sklearn_scores,
            "independent scikit-learn metric calls, widening scores if needed",
        )
    if name == "streaming":
        batches = [
            (scores[start : start + batch_size], references[start : start + batch_size])
            for start in range(0, len(scores), batch_size)
        ]
        return Case(lambda: stream, "fresh evaluator, prepared batches, and final scores")
    if name == "update":
        return Case(
            lambda: lambda: state_for(scores, references),
            "fresh evaluator and validated append into retained state",
        )
    if name == "compute":
        return Case(
            lambda: state_for(scores, references).compute,
            "repeated compute on a populated state, including the scratch sort",
        )
    if name == "merge":
        return Case(merge_setup, "append a prepared shard to a prepared receiver")
    if name == "list-prep":
        return Case(
            lambda: lambda: (scores.tolist(), references.tolist()),
            "explicit Python list conversion",
            scoring=False,
        )
    if name == "list-e2e":
        return Case(
            lambda: lambda: evalrs.evaluate_binary_scores(scores.tolist(), references.tolist(), metrics),
            "Python list conversion plus one-shot API",
        )
    if name == "packed-e2e":
        return Case(
            lambda: lambda: evalrs.evaluate_binary_scores(
                np.ascontiguousarray(scores), np.ascontiguousarray(references), metrics
            ),
            "explicit NumPy contiguous packing plus one-shot API",
        )
    raise ValueError(f"unknown benchmark case {name}")


def scores_from(result):
    if isinstance(result, tuple):
        return result[0]
    return result.compute() if hasattr(result, "compute") else result


def timed(case, warmups, repeats):
    elapsed = []
    for repeat in range(warmups + repeats):
        operation = case.prepare()
        start = time.perf_counter_ns()
        result = operation()
        duration = time.perf_counter_ns() - start
        del result
        if repeat >= warmups:
            elapsed.append(duration)
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--positive-rate", type=float, default=0.25)
    parser.add_argument("--distinct", type=int, default=0, help="0 draws continuous scores")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--layout", choices=("contiguous", "strided"), default="contiguous")
    parser.add_argument("--order", choices=("random", "sorted"), default="random")
    parser.add_argument("--profile", choices=("both", *METRICS), default="both")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lists", action="store_true")
    parser.add_argument("--memory-case", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (args.samples >= 2 and 0 < args.positive_rate < 1 and args.distinct >= 0
            and args.batch_size > 0 and args.warmups >= 0 and args.repeats > 0):
        parser.error("invalid sample count, positive rate, distinct count, batch size or repeat count")

    scores, references = inputs(args)
    metrics = METRICS if args.profile == "both" else (args.profile,)
    if args.memory_case:
        case = make_case(args.memory_case, scores, references, metrics, args.batch_size)
        operation = case.prepare()
        before = live_memory_mib()
        result = operation()
        print(json.dumps({"pre_call_mib": before, "peak_mib": memory_mib(), "live_mib": live_memory_mib()}))
        del result
        return

    environment = version_info()
    environment["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps({"environment": environment, "configuration": vars(args), "metrics": metrics}), flush=True)
    expected = numpy_scores(scores, references, metrics)
    names = ["ready", "streaming", "update", "compute", "merge", "independent", "numpy", "sklearn"]
    if args.lists:
        names += ["list-prep", "list-e2e"]
    if args.layout != "contiguous":
        names.append("packed-e2e")
    for name in names:
        case = make_case(name, scores, references, metrics, args.batch_size)
        max_abs_error = None
        if case.scoring:
            actual = scores_from(case.prepare()())
            observed = [actual[key] for key in metrics]
            reference = [expected[key] for key in metrics]
            np.testing.assert_allclose(observed, reference, rtol=1e-12, atol=1e-14)
            max_abs_error = max(abs(a - b) for a, b in zip(observed, reference))
        elapsed = timed(case, args.warmups, args.repeats)
        command = [sys.executable, __file__, *sys.argv[1:], "--memory-case", name]
        memory = json.loads(subprocess.check_output(command, text=True))
        median = statistics.median(elapsed)
        print(json.dumps({
            "case": name, "boundary": case.boundary, "timings_ns": elapsed,
            "median_ns": median, "rows_per_second": args.samples * 1e9 / median,
            "max_abs_error": max_abs_error, "memory": memory,
        }), flush=True)


if __name__ == "__main__":
    main()
