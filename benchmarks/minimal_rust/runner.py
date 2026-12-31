"""Run Minimal Rust and production on matched native and ready API workloads."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import numpy as np

from timing import measure

sys.modules.setdefault("runner", sys.modules[__name__])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

Metrics = tuple[str, ...]
Scores = dict[str, float]
Operation = Callable[[], Scores]


@dataclass
class Workload:
    domain: str
    name: str
    arrays: tuple[np.ndarray, ...]
    metrics: Metrics
    combinations: dict[str, Metrics]
    reference: Callable[[Metrics], Scores]
    comparators: Callable[[Metrics, str], dict[str, Operation]]
    config: dict
    tolerance: float = 1e-10

    @property
    def rows(self):
        if self.domain == "multilabel":
            return len(self.arrays[1]) - 1
        return len(self.arrays[0])


@dataclass
class Profile:
    code: str
    name: str
    metrics: Metrics
    expected: Scores
    calls: dict[str, Operation]


def ready(work, module, metrics):
    if work.domain == "classification":
        return lambda: module.evaluate(*work.arrays, metrics, num_classes=work.config["classes"])
    if work.domain == "multilabel":
        return lambda: module.evaluate_multilabel_sparse(
            *work.arrays, metrics, num_classes=work.config["classes"],
        )
    if work.domain == "regression":
        return lambda: module.evaluate_regression(*work.arrays, metrics)
    if work.domain == "weighted_regression":
        p, y, w = work.arrays
        return lambda: module.evaluate_regression(p, y, metrics, sample_weight=w)
    if work.domain == "probability":
        return lambda: module.evaluate_probabilities(
            *work.arrays, metrics, num_classes=work.config["classes"],
            calibration_bins=work.config["bins"],
            normalization_atol=work.config.get("normalization_atol", 8 * 2**-23),
        )
    if work.domain == "ranking":
        return lambda: module.evaluate_binary_scores(*work.arrays, metrics)
    raise ValueError(f"unknown domain {work.domain}")


def independent(calls):
    def compute():
        scores = {}
        for call in calls:
            scores.update(call())
        return scores
    return compute


def profiles(work, production, diagnostic):
    def one_shot(metrics, code):
        return {
            "minimal_rust": ready(work, diagnostic, metrics),
            "evalrs_ready": ready(work, production, metrics),
            **work.comparators(metrics, code),
        }

    def build(code, name, metrics, calls):
        expected = work.reference(metrics)
        if set(expected) != set(metrics):
            raise ValueError(f"{work.domain}/{work.name}: reference scores do not match {metrics}")
        return Profile(code, name, metrics, expected, calls)

    result = [
        build("A", metric, (metric,), one_shot((metric,), "A"))
        for metric in work.metrics
    ]
    singles = [one_shot((metric,), "B") for metric in work.metrics]
    result.append(build("B", "all_independent", work.metrics, {
        name: independent([metrics[name] for metrics in singles])
        for name in singles[0] if all(name in metrics for metrics in singles)
    }))
    result.append(build("C", "all_fused", work.metrics, one_shot(work.metrics, "C")))
    result.extend(
        build("D", name, metrics, one_shot(metrics, "D"))
        for name, metrics in work.combinations.items()
    )
    result.append(build("streaming", "all_streaming", work.metrics,
                        work.comparators(work.metrics, "streaming")))
    return result


def finite(value):
    return value if math.isfinite(value) else None


def native(work, matrix, args):
    native_profiles = [profile for profile in matrix if profile.code != "streaming"]
    with tempfile.TemporaryDirectory(prefix="minimal-rust-inputs-") as directory:
        folder = Path(directory)
        for index, array in enumerate(work.arrays):
            np.ascontiguousarray(array).tofile(folder / f"{index}.bin")
        (folder / "profiles.tsv").write_text("".join(
            "\t".join((profile.code, ",".join(profile.metrics), *(
                str(float(profile.expected[name])) for name in profile.metrics
            ))) + "\n" for profile in native_profiles
        ))
        command = [
            str(args.native), directory, work.domain, str(work.config.get("classes", 0)),
            str(work.config.get("bins", 15)), str(work.config.get("normalization_atol", 8 * 2**-23)),
            str(args.warmups), str(args.repeats), str(work.tolerance),
            *(array.dtype.name for array in work.arrays),
        ]
        run = subprocess.run(command, capture_output=True, text=True, check=False)
    if run.returncode:
        reason = "native subprocess failed: " + run.stderr.strip()
        for profile in native_profiles:
            for name in ("minimal_rust", "evalrs_core"):
                yield profile, name, unavailable(reason)
        return
    for line in run.stdout.splitlines():
        index, name, valid, absolute, relative, samples = line.split("\t")
        result = {
            "status": "ok" if valid == "true" else "numerical_mismatch",
            "samples_ns": [int(sample) for sample in samples.split(",") if sample],
            "max_abs_error": finite(float(absolute)),
            "max_rel_error": finite(float(relative)),
        }
        if result["status"] != "ok":
            result["reason"] = "native result failed the shared reference tolerance"
        yield native_profiles[int(index)], name, result


def unavailable(reason):
    return {"status": "unavailable", "reason": reason, "samples_ns": []}


def validation(name):
    if name.startswith(("evalrs", "sklearn")) or "validated" in name:
        return "validated"
    return "trusted"


def record(work, profile, implementation, boundary, result):
    samples = result["samples_ns"]
    median = statistics.median(samples) if samples else None
    mad = statistics.median(abs(value - median) for value in samples) if samples else None
    return {
        "domain": work.domain, "workload": work.name, "rows": work.rows,
        "profile": profile.code, "metric_profile": profile.name, "metrics": profile.metrics,
        "implementation": implementation, "boundary": boundary,
        "validation": validation(implementation), "median_ns": median, "mad_ns": mad,
        "rows_per_second": work.rows * 1e9 / median if median else None,
        "peak_rss_bytes": None, "tolerance": work.tolerance, **result,
    }


def config_record(work):
    return {
        "domain": work.domain, "workload": work.name, "rows": work.rows,
        "config": work.config,
        "arrays": [{
            "dtype": array.dtype.name, "shape": array.shape, "strides_bytes": array.strides,
            "sha256_c_order": hashlib.sha256(memoryview(np.ascontiguousarray(array).reshape(-1)).cast("B")).hexdigest(),
        } for array in work.arrays],
    }


def execute(work, args, production, diagnostic):
    matrix = profiles(work, production, diagnostic)
    for profile, name, result in native(work, matrix, args):
        yield record(work, profile, name, "native_prepared", result)

    baselines = dict.fromkeys(name for profile in matrix if profile.code != "streaming" for name in profile.calls)
    for profile in matrix:
        streaming = profile.code == "streaming"
        results = measure(profile.calls, profile.expected, args.warmups, args.repeats,
                          work.tolerance, memory=args.memory and profile.code == "C")
        if not streaming:
            for name in baselines:
                if name not in results:
                    results[name] = unavailable(
                        "no equivalent implementation for these requested metrics and execution profile"
                    )
        else:
            results["minimal_rust"] = unavailable("benchmark-only one-shot implementation")
        boundary = "streaming_ready" if streaming else "python_ready"
        for name, result in results.items():
            yield record(work, profile, name, boundary, result)


def dump(stream, value):
    print(json.dumps(value, allow_nan=False, default=lambda obj: obj.item()), file=stream, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--domain", action="append", choices=(
        "classification", "multilabel", "regression", "weighted_regression", "probability", "ranking",
    ))
    parser.add_argument("--workload", action="append", help="exact workload name, repeatable")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--memory", action="store_true", help="isolated Python Profile C peak RSS")
    args = parser.parse_args()
    args.native = args.native.resolve()
    if args.warmups < 0 or args.repeats < 1:
        parser.error("warmups must be nonnegative and repeats must be positive")

    import evalrs
    import _minimal_rust

    selected = set(args.domain or ())
    groups = {
        "classification_cases": {"classification", "multilabel"},
        "float_cases": {"regression", "weighted_regression", "probability"},
        "ranking_cases": {"ranking"},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "workloads.jsonl").open("x") as configurations, (
        args.output / "measurements.jsonl"
    ).open("x") as output:
        for module, domains in groups.items():
            if selected and selected.isdisjoint(domains):
                continue
            for work in importlib.import_module(module).cases():
                if selected and work.domain not in selected:
                    continue
                if args.workload and work.name not in args.workload:
                    continue
                print(f"{work.domain} / {work.name}", file=sys.stderr, flush=True)
                dump(configurations, config_record(work))
                for row in execute(work, args, evalrs, _minimal_rust):
                    dump(output, row)


if __name__ == "__main__":
    main()
