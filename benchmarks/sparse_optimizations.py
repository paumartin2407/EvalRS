"""Measure sparse multilabel paths on the same deterministic flat data.

Run each build and path in a fresh process. PYTHONPATH selects an unpacked wheel.
The run distinguishes ready inputs from input packing and reports process RSS
from a separate memory-only run when --memory is set.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import scipy
from scipy import sparse

import evalrs
from multilabel import METRICS, fused_csr_scores


def dataset(args):
    rng = np.random.default_rng(args.seed)
    start = rng.integers(args.classes, size=args.rows)
    if args.skewed:
        popular = rng.random(args.rows) < 0.9
        start[popular] %= max(1, args.classes // 100)
    shift = np.where(rng.random(args.rows) < args.overlap, 0, args.active)
    positions = np.arange(args.active)
    predictions = ((start[:, None] + positions) % args.classes).astype(args.dtype).ravel()
    references = ((start[:, None] + shift[:, None] + positions) % args.classes).astype(args.dtype).ravel()
    offsets = np.arange(args.rows + 1, dtype=args.dtype) * args.active
    return predictions, offsets, references, offsets


def indicators(data, args):
    shape = (args.rows, args.classes)

    def indicator(indices, offsets):
        result = sparse.csr_matrix((np.ones(indices.size, dtype=bool), indices, offsets), shape=shape)
        result.sort_indices()
        return result

    return indicator(*data[:2]), indicator(*data[2:])


def batch_views(data, args):
    if args.mode == "one-shot":
        return [data]
    p, po, r, ro = data
    batches = []
    for start in range(0, args.rows, args.batch):
        end = min(start + args.batch, args.rows)
        batches.append((p[po[start]:po[end]], po[start:end + 1] - po[start],
                        r[ro[start]:ro[end]], ro[start:end + 1] - ro[start]))
    return batches


def pack(batches, args):
    if args.path in ("list", "list-e2e"):
        return [tuple(values.tolist() for values in batch) for batch in batches]
    if args.path == "nested":
        return [
            ([p[a:b].tolist() for a, b in zip(po[:-1], po[1:])],
             [r[a:b].tolist() for a, b in zip(ro[:-1], ro[1:])])
            for p, po, r, ro in batches
        ]
    if args.layout == "strided":
        def strided(values):
            storage = np.empty(2 * values.size, dtype=values.dtype)
            view = storage[::2]
            view[:] = values
            return view

        return [tuple(strided(values) for values in batch) for batch in batches]
    return batches


def make_operation(data, args, metrics):
    if args.path == "csr":
        csr = indicators(data, args)
        return lambda: (fused_csr_scores(*csr), None)
    batches = batch_views(data, args)
    ready = None if args.path == "list-e2e" else pack(batches, args)
    kwargs = {"metrics": metrics, "num_classes": args.classes}
    nested = args.path == "nested"

    def run():
        inputs = pack(batches, args) if ready is None else ready
        if args.mode == "one-shot":
            evaluate = evalrs.evaluate_multilabel if nested else evalrs.evaluate_multilabel_sparse
            return evaluate(*inputs[0], **kwargs), None

        evaluator = evalrs.MultilabelEvaluator(**kwargs)
        update = evaluator.update if nested else evaluator.update_sparse
        for batch in inputs:
            update(*batch)
        return evaluator.compute(), evaluator

    return run


def memory_kib():
    results = {}
    if sys.platform == "linux":
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, value, _ = line.split()
                results[key[:-1]] = int(value)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--classes", type=int, required=True)
    parser.add_argument("--active", type=int, required=True)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--mode", choices=("one-shot", "streaming"), required=True)
    parser.add_argument("--path", choices=("list", "list-e2e", "nested", "numpy", "csr"), required=True)
    parser.add_argument("--dtype", choices=("int32", "int64"), default="int32")
    parser.add_argument("--layout", choices=("contiguous", "strided"), default="contiguous")
    parser.add_argument("--overlap", type=float, default=0.6)
    parser.add_argument("--skewed", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--subset-only", action="store_true")
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    if args.rows < 1 or args.batch < 1 or args.classes < 1 or not 0 <= args.active <= args.classes // 2:
        parser.error("require positive rows, batch and classes, and active counts in 0..classes/2")
    if not 0 <= args.overlap <= 1 or args.warmups < 0 or args.repeats < 1:
        parser.error("overlap must be within 0..1, with nonnegative warmups and positive repeats")
    if args.path == "csr" and args.mode != "one-shot":
        parser.error("the fused CSR comparator evaluates a complete batch")
    if args.layout == "strided" and args.path != "numpy":
        parser.error("strided layout applies to the NumPy API path")
    if max(args.classes - 1, args.rows * args.active) > np.iinfo(args.dtype).max:
        parser.error("the selected dtype cannot represent class IDs or offsets")

    metrics = ("subset_accuracy",) if args.subset_only else METRICS
    data = dataset(args)
    start = time.perf_counter_ns()
    run = make_operation(data, args, metrics)
    preparation_ns = time.perf_counter_ns() - start
    result = {
        "workload": vars(args),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "evalrs": evalrs.__version__,
        "extension": str(Path(evalrs._native.__file__).resolve()),
        "extension_sha256": hashlib.sha256(Path(evalrs._native.__file__).read_bytes()).hexdigest(),
        "cpus": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "threads": {
            name: os.getenv(name) for name in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "RAYON_NUM_THREADS", "EVALRS_MULTILABEL_MIN_ROWS",
            )
        },
        "preparation_ns": preparation_ns,
    }
    if args.memory:
        result["prepared_kib"] = memory_kib()
        scores, evaluator = run()
        result["after_operation_kib"] = memory_kib()
        del evaluator
        result["after_drop_kib"] = memory_kib()
    else:
        expected = fused_csr_scores(*indicators(data, args))
        scores, evaluator = run()
        del evaluator
        assert tuple(scores) == (METRICS if args.path == "csr" else metrics)
        np.testing.assert_allclose(
            [scores[name] for name in metrics], [expected[name] for name in metrics],
            rtol=1e-10, atol=1e-12,
        )
        for _ in range(args.warmups):
            run()
        times = []
        for _ in range(args.repeats):
            start = time.perf_counter_ns()
            scores, evaluator = run()
            times.append(time.perf_counter_ns() - start)
            del evaluator
        result["median_ns"] = statistics.median(times)
        result["rows_per_second"] = args.rows * 1e9 / result["median_ns"]
        result["all_ns"] = times
    result["scores"] = scores
    print(json.dumps(result))


if __name__ == "__main__":
    main()
