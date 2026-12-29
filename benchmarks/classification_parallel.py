"""Measure ready int32 NumPy API calls with the experimental multiclass engine."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from classification import (
    PROFILES,
    check_result,
    fused_numpy,
    labels,
    make_case,
    median_time_ns,
    memory_mib,
    version_info,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1_000_000)
    parser.add_argument("--classes", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16_384)
    parser.add_argument("--distribution", choices=("uniform", "imbalanced"), default="imbalanced")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("one-shot", "streaming"), default="one-shot")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--memory-worker", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if min(options.samples, options.classes, options.batch_size) < 1:
        parser.error("samples, classes and batch size must be positive")
    if options.warmups < 0 or options.repeats < 2:
        parser.error("warmups must be nonnegative and repeats must be at least two")

    predictions, references = labels(
        options.samples, options.classes, options.seed, options.distribution
    )
    requested = PROFILES["all"]
    case = make_case(
        "evalrs-numpy-int32",
        options.mode,
        predictions,
        references,
        options.classes,
        requested,
        options.batch_size,
    )
    if options.memory_worker:
        case.run()
        print(json.dumps(memory_mib()))
        return

    expected = fused_numpy(
        ((predictions, references),), options.classes, requested
    )
    check_result(case, case.run(), expected, requested, predictions, references)
    median_ns = median_time_ns(case.run, options.warmups, options.repeats)
    command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--memory-worker"]
    peak = json.loads(subprocess.check_output(command, text=True))
    print(json.dumps({
        **version_info(),
        "min_samples": os.environ.get("EVALRS_PARALLEL_MIN_SAMPLES"),
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS"),
        "boundary": case.boundary,
        "workload": {key: value for key, value in vars(options).items() if key != "memory_worker"},
        "median_ms": median_ns / 1e6,
        "samples_per_second": options.samples * 1e9 / median_ns,
        "isolated_peak_rss_mib": peak,
    }))


if __name__ == "__main__":
    main()
