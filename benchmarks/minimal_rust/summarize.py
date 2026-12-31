"""Regenerate matched-profile latency ratios from a Minimal Rust matrix."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics

TRUSTED_REFERENCES = {"numpy_trusted", "numpy_sorting", "scipy_csr_trusted"}
MATCHED_BOUNDARIES = ("native_prepared", "python_ready")
COMPARISON_FIELDS = (
    "domain", "workload", "rows", "profile", "metric_profile", "metrics",
    "dtypes", "layout", "classes", "batch_size",
    "minimal_native_ns", "production_native_ns", "production_overhead_factor",
    "production_comparison_note", "minimal_ready_ns", "production_ready_ns",
    "trusted_reference", "trusted_reference_ns", "native_competitiveness",
    "reference_comparison_note",
    "minimal_native_max_abs_error", "minimal_ready_max_abs_error",
    "minimal_ready_peak_rss_bytes", "production_ready_peak_rss_bytes",
    "trusted_reference_peak_rss_bytes",
)
FUSION_FIELDS = (
    "domain", "workload", "rows", "metrics", "boundary", "independent_implementation",
    "fused_implementation", "independent_ns", "fused_ns", "fusion_speedup", "note",
)


def jsonlines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def latency(row):
    if row and row["status"] == "ok" and row["median_ns"] and row["median_ns"] > 0:
        return row["median_ns"]
    return None


def ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator is not None else None


def measurement_note(row, label):
    if row is None:
        return f"{label} unavailable in this timing boundary"
    if latency(row) is None:
        return f"{label}: {row.get('reason') or 'no positive verified latency'}"
    return ""


def index(records):
    profiles = defaultdict(dict)
    for row in records:
        key = row["domain"], row["workload"], row["profile"], row["metric_profile"]
        entry = row["boundary"], row["implementation"]
        if entry in profiles[key]:
            raise ValueError(f"duplicate measurement at {key}, {entry}")
        if profiles[key] and next(iter(profiles[key].values()))["metrics"] != row["metrics"]:
            raise ValueError(f"inconsistent metric set at {key}")
        profiles[key][entry] = row
    return profiles


def trusted_reference(series, workload):
    candidates = []
    incomparable = []
    issues = []
    for (boundary, name), row in series.items():
        if boundary != "python_ready" or name not in TRUSTED_REFERENCES or row["validation"] != "trusted":
            continue
        config = workload["config"]
        if name == "scipy_csr_trusted" and config.get("scipy_layout", "contiguous") != config.get(
            "layout", "contiguous"
        ):
            if latency(row) is not None:
                incomparable.append(row)
            issues.append(
                "SciPy receives contiguous CSR buffers while the Rust APIs receive strided arrays"
            )
        elif latency(row) is not None:
            candidates.append(row)
        else:
            issues.append(measurement_note(row, name))
    selected = min(candidates, key=lambda row: row["median_ns"], default=None)
    if selected:
        return selected, ""
    fallback = min(incomparable, key=lambda row: row["median_ns"], default=None)
    return fallback, "; ".join(issues) or "no matching trusted ready-input reference"


def comparison_rows(profiles, workloads):
    for (domain, name, profile, metric_profile), series in profiles.items():
        work = workloads[domain, name]
        row = next(iter(series.values()))
        reference, reference_note = trusted_reference(series, work)
        minimal_native = series.get(("native_prepared", "minimal_rust"))
        production_native = series.get(("native_prepared", "evalrs_core"))
        minimal_ready = series.get(("python_ready", "minimal_rust"))
        production_ready = series.get(("python_ready", "evalrs_ready"))
        overhead = ratio(latency(production_native), latency(minimal_native))
        competitive = ratio(latency(reference), latency(minimal_ready)) if not reference_note else None
        yield {
            "domain": domain,
            "workload": name,
            "rows": row["rows"],
            "profile": profile,
            "metric_profile": metric_profile,
            "metrics": ",".join(row["metrics"]),
            "dtypes": ",".join(array["dtype"] for array in work["arrays"]),
            "layout": work["config"].get("layout", "contiguous"),
            "classes": work["config"].get("classes"),
            "batch_size": work["config"].get("batch_size"),
            "minimal_native_ns": latency(minimal_native),
            "production_native_ns": latency(production_native),
            "production_overhead_factor": overhead,
            "production_comparison_note": (
                measurement_note(production_native, "production native")
                or measurement_note(minimal_native, "Minimal Rust native")
            ),
            "minimal_ready_ns": latency(minimal_ready),
            "production_ready_ns": latency(production_ready),
            "trusted_reference": reference["implementation"] if reference else None,
            "trusted_reference_ns": latency(reference),
            "native_competitiveness": competitive,
            "reference_comparison_note": (
                reference_note or measurement_note(minimal_ready, "Minimal Rust ready")
            ),
            "minimal_native_max_abs_error": (minimal_native or {}).get("max_abs_error"),
            "minimal_ready_max_abs_error": (minimal_ready or {}).get("max_abs_error"),
            "minimal_ready_peak_rss_bytes": (minimal_ready or {}).get("peak_rss_bytes"),
            "production_ready_peak_rss_bytes": (production_ready or {}).get("peak_rss_bytes"),
            "trusted_reference_peak_rss_bytes": (reference or {}).get("peak_rss_bytes"),
        }


def fusion_rows(profiles):
    for (domain, workload, profile, _), independent in profiles.items():
        if profile != "B":
            continue
        fused = profiles.get((domain, workload, "C", "all_fused"), {})
        for boundary in MATCHED_BOUNDARIES:
            paths = sorted({
                name for timed_boundary, name in (independent.keys() | fused.keys())
                if timed_boundary == boundary
            })
            for path in paths:
                left_path = "sklearn_independent" if path == "sklearn_grouped" else path
                left = independent.get((boundary, left_path))
                right = fused.get((boundary, path))
                row = left or right
                note = (
                    measurement_note(left, "independent workflow")
                    or measurement_note(right, "fused workflow")
                )
                if left and right and left["metrics"] != right["metrics"]:
                    note = "independent and fused metric requests differ"
                speedup = ratio(latency(left), latency(right)) if not note else None
                if not note and left_path != path:
                    note = "independent scikit-learn calls divided by library-supported grouped calls"
                yield {
                    "domain": domain,
                    "workload": workload,
                    "rows": row["rows"],
                    "metrics": ",".join(row["metrics"]),
                    "boundary": boundary,
                    "independent_implementation": left_path,
                    "fused_implementation": path,
                    "independent_ns": latency(left),
                    "fused_ns": latency(right),
                    "fusion_speedup": speedup,
                    "note": note,
                }


def write_table(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def span(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def domain_summary(records, comparisons, fusion):
    domains = defaultdict(list)
    for record in records:
        domains[record["domain"]].append(record)
    result = {}
    for domain, rows in domains.items():
        fused = [
            row for row in comparisons if row["domain"] == domain and row["profile"] == "C"
        ]
        fusion_paths = defaultdict(list)
        for row in fusion:
            if row["domain"] == domain:
                key = f"{row['fused_implementation']} ({row['boundary']})"
                fusion_paths[key].append(row["fusion_speedup"])
        errors = defaultdict(list)
        for row in rows:
            if row["status"] == "ok":
                errors[f"{row['implementation']} ({row['boundary']})"].append(row["max_abs_error"])
        result[domain] = {
            "workloads": len({row["workload"] for row in rows}),
            "measurement_rows_by_profile": dict(Counter(row["profile"] for row in rows)),
            "measurement_statuses": dict(Counter(row["status"] for row in rows)),
            "all_fused_ratios": {
                field: span(row[field] for row in fused)
                for field in ("native_competitiveness", "production_overhead_factor")
            },
            "fusion_speedup": {name: span(values) for name, values in sorted(fusion_paths.items())},
            "max_abs_error": {
                name: max((value for value in values if value is not None), default=None)
                for name, values in sorted(errors.items())
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    folder = parser.parse_args().raw_dir
    if (folder / "measurements.jsonl").is_file():
        domain_folders = [folder]
    else:
        domain_folders = sorted(path.parent for path in folder.glob("*/measurements.jsonl"))
    if not domain_folders:
        parser.error(f"no measurements.jsonl files under {folder}")
    records = [
        row for domain in domain_folders for row in jsonlines(domain / "measurements.jsonl")
    ]
    workloads = {
        (work["domain"], work["workload"]): work
        for domain in domain_folders for work in jsonlines(domain / "workloads.jsonl")
    }
    profiles = index(records)
    comparisons = list(comparison_rows(profiles, workloads))
    fusion = list(fusion_rows(profiles))
    write_table(folder / "comparisons.csv", COMPARISON_FIELDS, comparisons)
    write_table(folder / "fusion.csv", FUSION_FIELDS, fusion)
    summary = domain_summary(records, comparisons, fusion)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
