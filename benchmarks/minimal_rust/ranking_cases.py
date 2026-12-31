"""Exact binary-ranking workloads and ready-input reference paths."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import binary_ranking
from runner import Workload


def trusted_numpy(scores, references, metrics):
    """Reuse one argsort, tie grouping and prefix scan for all requested scores."""
    if len(scores) == 0:
        return dict.fromkeys(metrics, float("nan"))
    total_pos = int(np.count_nonzero(references))
    total_neg = len(scores) - total_pos
    if total_pos == 0 or total_neg == 0:
        return {
            metric: float("nan") if metric == "roc_auc" else float(total_pos != 0)
            for metric in metrics
        }
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    ends = np.r_[starts[1:], len(scores)]
    group_pos = np.add.reduceat(references[order], starts, dtype=np.int64)
    pos = np.cumsum(group_pos)
    result = {}
    if "roc_auc" in metrics:
        group_neg = ends - starts - group_pos
        lower_neg = total_neg - (ends - pos)
        result["roc_auc"] = float(
            np.dot(group_pos, lower_neg + 0.5 * group_neg) / (total_pos * total_neg)
        )
    if "average_precision" in metrics:
        result["average_precision"] = float(np.dot(group_pos, pos / ends) / total_pos)
    return result


def make_workload(name, args, scores, references, *, single_class=False):
    def reference(metrics):
        return trusted_numpy(scores, references, metrics)

    def comparators(metrics, profile):
        if profile == "streaming":
            case = binary_ranking.make_case("streaming", scores, references, metrics, args.batch_size)
            operation = case.prepare()
            return {"evalrs_streaming": lambda: binary_ranking.scores_from(operation())}
        result = {"numpy_trusted": lambda: reference(metrics)}
        if profile in ("A", "B") and not single_class:
            case = binary_ranking.make_case("sklearn", scores, references, metrics, args.batch_size)
            result["sklearn"] = case.prepare()
        return result

    return Workload(
        domain="ranking",
        name=name,
        arrays=(scores, references),
        metrics=binary_ranking.METRICS,
        combinations={"roc_auc_average_precision": binary_ranking.METRICS},
        reference=reference,
        comparators=comparators,
        config={**vars(args), "reference_dtype": str(references.dtype)},
        tolerance=1e-12,
    )


def cases():
    workloads = [
        ("small", {"samples": 1_000, "batch_size": 128}),
        ("random", {"samples": 250_000}),
        ("ties", {
            "samples": 250_000, "distinct": 32, "positive_rate": 0.01,
            "dtype": "float32", "batch_size": 4096,
        }),
        ("strided", {
            "samples": 100_000, "distinct": 1000, "layout": "strided", "batch_size": 1024,
        }),
        ("sorted", {"samples": 250_000, "order": "sorted"}),
        ("large", {
            "samples": 1_000_000, "positive_rate": 0.05, "dtype": "float32",
            "batch_size": 32768,
        }),
        ("constant_signed_zero", {"samples": 10_000, "distinct": 1}),
        ("all_negative", {"samples": 10_000, "positive_rate": 0.0}),
        ("all_positive", {"samples": 10_000, "positive_rate": 1.0}),
    ]
    defaults = {
        "seed": 42, "batch_size": 8192, "order": "random", "layout": "contiguous",
        "dtype": "float64", "positive_rate": 0.25, "distinct": 0,
    }
    for name, config in workloads:
        args = SimpleNamespace(**(defaults | config))
        scores, references = binary_ranking.inputs(args)
        if name == "constant_signed_zero":
            scores[::2] = -0.0
        single_class = args.positive_rate in (0.0, 1.0)
        if single_class:
            references.fill(int(args.positive_rate))
        yield make_workload(name, args, scores, references, single_class=single_class)
