"""Shared verification, serial timing and isolated Linux memory sampling."""

from __future__ import annotations

import math
import multiprocessing
from pathlib import Path
import sys
import time


def agreement(actual, expected, tolerance):
    """Check all requested keys and compare scores with absolute and relative tolerances."""
    if set(actual) != set(expected):
        return {
            "status": "numerical_mismatch",
            "reason": f"result keys {list(actual)!r} differ from {list(expected)!r}",
            "max_abs_error": None,
            "max_rel_error": None,
        }

    max_abs_error = 0.0
    max_rel_error = 0.0
    unbounded_relative = False
    mismatches = []
    error_detail = {}
    for name, reference_value in expected.items():
        value = float(actual[name])
        reference = float(reference_value)
        if value == reference or (math.isnan(value) and math.isnan(reference)):
            error_detail[name] = {"abs_error": 0.0, "rel_error": 0.0}
            continue
        if not (math.isfinite(value) and math.isfinite(reference)):
            mismatches.append(name)
            max_abs_error = math.inf
            unbounded_relative = True
            error_detail[name] = {"abs_error": None, "rel_error": None}
            continue

        error = abs(value - reference)
        relative = error / abs(reference) if reference else math.inf
        error_detail[name] = {
            "abs_error": error if math.isfinite(error) else None,
            "rel_error": relative if math.isfinite(relative) else None,
        }
        max_abs_error = max(max_abs_error, error)
        if math.isfinite(relative):
            max_rel_error = max(max_rel_error, relative)
        else:
            unbounded_relative = True
        if not math.isclose(value, reference, rel_tol=tolerance, abs_tol=tolerance):
            mismatches.append(name)

    result = {
        "status": "numerical_mismatch" if mismatches else "ok",
        "max_abs_error": max_abs_error if math.isfinite(max_abs_error) else None,
        "max_rel_error": None if unbounded_relative else max_rel_error,
        "metric_errors": error_detail,
    }
    if mismatches:
        result["reason"] = f"scores outside tolerance for {', '.join(mismatches)}"
    return result


def _memory_worker(connection, call):
    with connection:
        try:
            def memory_status():
                status = Path("/proc/self/status").read_text().splitlines()
                return {
                    label.removesuffix(":"): int(value) * 1024
                    for line in status
                    if line.startswith(("VmHWM:", "VmRSS:"))
                    for label, value, _ in [line.split()]
                }

            before = memory_status()["VmRSS"]
            result = call()
            peak = memory_status()["VmHWM"]
            del result
            connection.send({"pre_call_rss_bytes": before, "peak_rss_bytes": peak})
        except Exception as error:
            connection.send({"memory_reason": f"{type(error).__name__}: {error}"})


def _memory(call):
    if sys.platform != "linux" or "fork" not in multiprocessing.get_all_start_methods():
        return {"memory_reason": "isolated VmHWM requires Linux and fork"}
    context = multiprocessing.get_context("fork")
    read, write = context.Pipe(duplex=False)
    process = context.Process(target=_memory_worker, args=(write, call))
    with write:
        try:
            process.start()
        except OSError as error:
            read.close()
            return {"memory_reason": f"could not start isolated memory process: {error}"}
    with read:
        try:
            if read.poll(120):
                return read.recv()
            return {"memory_reason": "isolated memory process timed out"}
        except EOFError:
            return {"memory_reason": "isolated memory process exited without a sample"}
        finally:
            process.join(1)
            if process.is_alive():
                process.kill()
                process.join()


def measure(calls, expected, warmups, repeats, tolerance, *, memory=False):
    """Check every baseline, then rotate consecutive serial measurement rounds.

    Baselines provide ready no-argument callables. Timings include their
    returned result construction and end before releasing that result.
    Optional Linux peak RSS uses a separate child per baseline after timing.
    """
    if warmups < 0 or repeats < 1:
        raise ValueError("measurement requires nonnegative warmups and positive repeats")

    records = {}
    for name, call in calls.items():
        record = {"samples_ns": [], "peak_rss_bytes": None}
        try:
            record.update(agreement(call(), expected, tolerance))
        except Exception as error:
            record.update(
                status="unavailable",
                reason=f"{type(error).__name__}: {error}",
                max_abs_error=None,
                max_rel_error=None,
            )
        records[name] = record

    eligible = [name for name, record in records.items() if record["status"] == "ok"]
    if not eligible:
        return records

    for round_index in range(warmups + repeats):
        offset = round_index % len(eligible)
        order = eligible[offset:] + eligible[:offset]
        for name in order:
            record = records[name]
            if record["status"] != "ok":
                continue
            call = calls[name]
            try:
                start = time.perf_counter_ns()
                result = call()
                elapsed = time.perf_counter_ns() - start
                del result
            except Exception as error:
                record.update(status="unavailable", reason=f"{type(error).__name__}: {error}")
                continue
            if round_index >= warmups:
                record["samples_ns"].append(elapsed)

    if memory:
        for name in eligible:
            if records[name]["status"] == "ok":
                records[name].update(_memory(calls[name]))
    return records
