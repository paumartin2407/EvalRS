"""Summarize a completed or in-progress threading campaign without rerunning it."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics


def median(values):
    return statistics.median(values) if values else None


def ms(value):
    return None if value is None else value / 1e6


def observations(path):
    with path.open() as handle:
        for line in handle:
            if line.endswith("\n"):
                yield json.loads(line)


def summarize(directory):
    raw = list(observations(directory / "observations.jsonl"))
    groups = defaultdict(list)
    for row in raw:
        case = json.dumps(row["scenario"], sort_keys=True)
        key = (row["phase"], row["boundary"], case, row["seed"], row["jobs"], tuple(row["cpus"]),
               row.get("campaign", ""), row.get("dataset_id", ""), row["threads"])
        groups[key].append(row)
    summaries = {}
    for key, rows in groups.items():
        phase, boundary, case, seed, jobs, cpus, campaign, dataset_id, threads = key
        case = json.loads(case)
        workload = case.pop("workload")
        trials = [r["result"] for r in rows]
        jobs_runs = [j for trial in trials for j in trial]
        warm = [median([median(j["warm_ns"]) for j in trial if j["warm_ns"]]) for trial in trials]
        warm = [latency for latency in warm if latency is not None]
        cold = [median([j["cold_ns"] for j in trial]) for trial in trials]
        aggregate = [
            median([workload["samples"] * jobs * 1e9 / max(round_ns) for round_ns in zip(*(j["warm_ns"] for j in trial))])
            for trial in trials
        ]
        aggregate = [rate for rate in aggregate if rate is not None]
        stages = [stage for run in jobs_runs for stage in run.get("multilabel_stages", [])]
        stage_fields = ("chunks", "worker_setup_sum_ns", "worker_count_sum_ns", "reduction_wall_ns")
        summaries[key] = dict(
            phase=phase, boundary=boundary, **workload, **case, seed=seed, jobs=jobs, cpus=",".join(map(str, cpus)),
            campaign=campaign, dataset_id=dataset_id,
            threads=threads, process_trials=len(trials), cold_ms=ms(median(cold)),
            cold_min_ms=ms(min(cold)), cold_max_ms=ms(max(cold)), warm_ms=ms(median(warm)),
            warm_min_ms=ms(min(warm) if warm else None), warm_max_ms=ms(max(warm) if warm else None),
            cold_update_ms=ms(median([j["cold_update_ns"] for j in jobs_runs if j.get("cold_update_ns") is not None])),
            warm_update_ms=ms(median([
                median([value for value in j["warm_update_ns"] if value is not None])
                for j in jobs_runs if any(value is not None for value in j.get("warm_update_ns", []))
            ])),
            import_evalrs_ms=ms(median([j["evalrs_import_ns"] for j in jobs_runs if "evalrs_import_ns" in j])),
            import_numpy_ms=ms(median([j["numpy_import_ns"] for j in jobs_runs if "numpy_import_ns" in j])),
            preparation_ms=ms(median([j["preparation_ns"] for j in jobs_runs if "preparation_ns" in j])),
            small_first_ms=ms(median([j["small_first_ns"] for j in jobs_runs if j.get("small_first_ns") is not None])),
            approximate_aggregate_samples_s=median(aggregate),
            median_process_peak_kib=median([j["peak_kib"] for j in jobs_runs if j["peak_kib"] is not None]),
            median_prepared_peak_kib=median([j["prepared_peak_kib"] for j in jobs_runs if j["prepared_peak_kib"] is not None]),
            median_cold_peak_kib=median([j["cold_peak_kib"] for j in jobs_runs if j["cold_peak_kib"] is not None]),
            **{f"median_{field}": median([stage[field] for stage in stages]) for field in stage_fields},
        )
    for key, case in summaries.items():
        baseline = summaries.get((*key[:-1], 0))
        for name in ("cold", "warm"):
            measured = case[f"{name}_ms"]
            case[f"{name}_speedup"] = baseline[f"{name}_ms"] / measured if baseline and measured else None

    ordered = [summaries[key] for key in sorted(summaries)]
    if not ordered:
        return
    fields = list(dict.fromkeys(field for case in ordered for field in case))
    with (directory / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(ordered)
    counts = Counter(row["phase"] for row in raw)
    text = [
        "# EvalRS threading campaign", "",
        f"Current phase: {((directory / 'phase.txt').read_text()).strip()}.",
        f"Completed observations: {len(raw):,}.",
        "", "| Phase | Observations |", "| --- | ---: |",
        *[f"| {phase} | {count:,} |" for phase, count in counts.items()],
        "", "## Primary one-shot Python API", "",
        "| Workload | Threads | Affinity CPUs | Runs | First call ms | Warm ms | Warm speedup |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ordered:
        if row["phase"] != "primary" or row["boundary"] != "python" or row["mode"] != "one-shot":
            continue
        speedup = "—" if row["warm_speedup"] is None else f'{row["warm_speedup"]:.2f}×'
        text.append(
            f'| {row["name"]} | {row["threads"]} | {len(row["cpus"].split(","))} | '
            f'{row["process_trials"]} | {row["cold_ms"]:.3f} | {row["warm_ms"]:.3f} | {speedup} |'
        )
    text.extend(("", "The CSV includes streaming, cold-start, concurrency, and native update results as they become available."))
    (directory / "summary.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
