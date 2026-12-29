"""Run and resume the EvalRS threading campaign. Raw observations are JSON Lines."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import select
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace


@dataclass(frozen=True)
class Workload:
    name: str
    family: str
    samples: int
    classes: int
    distribution: str = "imbalanced"
    agreement: float = 0.0
    active_labels: float = 4
    overlap: float = 0.6
    empty_rate: float = 0.1
    row_skew: bool = False


ANCHORS = (
    Workload("binary-balanced", "single", 1_000_000, 2, "uniform"),
    Workload("binary-imbalanced", "single", 10_000_000, 2, agreement=0.85),
    Workload("multiclass-100", "single", 1_000_000, 100),
    Workload("multiclass-1000", "single", 10_000_000, 1_000),
    Workload("multilabel-compat", "multilabel", 1_000, 100, "uniform"),
    Workload("multilabel-imbalanced", "multilabel", 20_000, 1_000, active_labels=6, overlap=0.5),
    Workload("multilabel-wide", "multilabel", 10_000, 200_000, "uniform", overlap=0.7),
    Workload("multilabel-large", "multilabel", 250_000, 1_000, active_labels=8),
)
BATCHES = (128, 1_024, 4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144)
THREADS = (0, 1, 2, 4, 8, 16)
SINGLE_METRICS = (
    "accuracy", "precision_macro", "recall_macro", "f1_macro", "balanced_accuracy",
    "mcc", "cohen_kappa", "precision_weighted", "recall_weighted", "f1_weighted",
)
MULTI_METRICS = (
    "hamming_loss", "jaccard_samples", "subset_accuracy", "f1_micro", "f1_macro", "f1_samples",
)


@dataclass(frozen=True)
class Scenario:
    workload: Workload
    mode: str = "one-shot"
    batch: int = 65_536
    layout: str = "default"
    profile: str = "all"
    reduction: str = "dense"
    balance: str = "rows"
    minimum: int = 1

    def metrics(self):
        names = MULTI_METRICS if self.workload.family == "multilabel" else SINGLE_METRICS
        if self.profile == "one":
            return ("subset_accuracy",) if self.workload.family == "multilabel" else names[:1]
        if self.profile == "macro":
            return ("f1_macro",) if self.workload.family == "multilabel" else names[1:4]
        return names


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def prepare(directory, w, seed):
    if (directory / "expected.json").is_file():
        return
    import numpy as np
    from classification import fused_numpy, labels
    from multilabel import generate, set_reference

    directory.mkdir(parents=True, exist_ok=True)
    metadata = {}
    if w.family == "multilabel":
        # Conservative preflight estimate including generator, Python packing, and scratch.
        if w.samples * (128 + 112 * w.active_labels) + 128 * 1024**2 > 1024**3:
            raise ValueError(f"{w.name} exceeds the 1 GiB workload planning budget")
        data = generate(SimpleNamespace(**asdict(w), seed=seed))
        expected = set_reference(*data.nested(), w.classes)
        arrays = {
            "predictions": data.predictions.indices, "references": data.references.indices,
            "prediction_offsets": data.predictions.offsets, "reference_offsets": data.references.offsets,
        }
        widths = np.diff(data.predictions.offsets) + np.diff(data.references.offsets)
        metadata = {
            "active_entries": int(widths.sum()), "max_row_entries": int(widths.max()),
            "both_empty_rows": int((widths == 0).sum()), "shared_entries": data.shared_count,
        }
    else:
        rng = np.random.default_rng(seed + 1)
        if w.distribution == "zipf":
            labels_array = np.arange(1, w.classes + 1)
            weights = labels_array.astype(float) ** -1.15
            weights /= weights.sum()
            predictions = rng.choice(w.classes, w.samples, p=weights).astype(np.int32)
            references = rng.choice(w.classes, w.samples, p=weights).astype(np.int32)
        else:
            predictions, references = labels(w.samples, w.classes, seed, w.distribution)
        match = rng.random(w.samples) < abs(w.agreement)
        if w.agreement > 0:
            predictions[match] = references[match]
        elif w.agreement < 0:
            predictions[match] = (references[match] + 1) % w.classes
        expected = fused_numpy(((predictions, references),), w.classes, SINGLE_METRICS)
        arrays = {"predictions": predictions, "references": references}
        metadata = {"observed_agreement": float((predictions == references).mean())}
    for name, array in arrays.items():
        np.asarray(array, dtype="<i4").tofile(directory / f"{name}.bin")
    write_json(directory / "expected.json", dict(scores=expected, observed=metadata))


def ranges(samples, mode, batch):
    start = index = 0
    while start < samples:
        width = samples if mode == "one-shot" else batch
        if mode == "irregular" and index % 2:
            width = max(1, width // 3)
        end = min(start + width, samples)
        yield start, end
        start = end
        index += 1


def peak():
    if not sys.platform.startswith("linux"):
        return None
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    return None


def worker(directory, payload):
    spec = json.loads(payload)
    from time import perf_counter_ns

    now = perf_counter_ns()
    import evalrs
    evalrs_import_ns = perf_counter_ns() - now
    now = perf_counter_ns()
    import numpy as np
    numpy_import_ns = perf_counter_ns() - now

    now = perf_counter_ns()
    directory = Path(directory)
    workload = spec["workload"]
    p, r = (np.fromfile(directory / f"{name}.bin", dtype="<i4") for name in ("predictions", "references"))
    layout = spec["layout"]
    modes = spec["mode"]
    split = tuple(ranges(workload["samples"], modes, spec["batch"]))
    kwargs = {"metrics": spec["metrics"], "num_classes": workload["classes"]}
    if workload["family"] == "single":
        if layout == "int64":
            p, r = p.astype(np.int64), r.astype(np.int64)
        elif layout == "strided":
            def strided(array):
                storage = np.empty(2 * len(array), dtype=np.int32)
                storage[::2] = array
                return storage[::2]
            p, r = strided(p), strided(r)
        elif layout == "list":
            p, r = p.tolist(), r.tolist()
        batches = [(p[start:end], r[start:end]) for start, end in split] if modes != "one-shot" else [(p, r)]
        def run():
            if modes == "one-shot":
                return evalrs.evaluate(*batches[0], **kwargs)
            evaluator = evalrs.Evaluator(**kwargs)
            for batch in batches:
                evaluator.update(*batch)
            return evaluator.compute()
    else:
        from evalrs import _native
        po, ro = (np.fromfile(directory / f"{name}_offsets.bin", dtype="<i4") for name in ("prediction", "reference"))
        nested = layout.startswith("nested")
        def pack(indices, offsets, start, end):
            base, limit = offsets[start], offsets[end]
            rows = indices[base:limit].tolist()
            local = (offsets[start:end + 1] - base).tolist()
            if nested:
                return ([rows[left:right] for left, right in zip(local, local[1:])],)
            return rows, local
        def prepare_batches():
            return [(*pack(p, po, start, end), *pack(r, ro, start, end)) for start, end in split]
        batches = None if layout.endswith("-e2e") else prepare_batches()
        def run():
            ready = batches if batches is not None else prepare_batches()
            if modes == "one-shot":
                call = _native.evaluate_multilabel if nested else _native.evaluate_multilabel_sparse
                return call(*ready[0], **kwargs)
            evaluator = _native.MultilabelEvaluator(**kwargs)
            update = evaluator.update if nested else evaluator.update_sparse
            for batch in ready:
                update(*batch)
            return evaluator.compute()
    preparation_ns = perf_counter_ns() - now
    prepared_peak_kib = peak()
    if spec["synchronize"]:
        print("ready", flush=True)
        sys.stdin.readline()
    start = perf_counter_ns()
    small_first_ns = None
    if spec["small_first"]:
        if workload["family"] == "single":
            evalrs.evaluate([0], [0], **kwargs)
        else:
            _native.evaluate_multilabel_sparse([0], [0, 1], [0], [0, 1], **kwargs)
        small_first_ns = perf_counter_ns() - start
        start = perf_counter_ns()
    scores = run()
    cold_ns = perf_counter_ns() - start
    cold_peak_kib = peak()
    for _ in range(spec["warmups"]):
        run()
    warm = []
    for _ in range(spec["repeats"]):
        if spec["synchronize"]:
            print("trial-ready", flush=True)
            sys.stdin.readline()
        start = perf_counter_ns()
        result = run()
        warm.append(perf_counter_ns() - start)
        del result
    print(json.dumps(dict(
        cold_ns=cold_ns, warm_ns=warm, evalrs_import_ns=evalrs_import_ns,
        numpy_import_ns=numpy_import_ns, preparation_ns=preparation_ns, small_first_ns=small_first_ns,
        scores=[scores[name] for name in spec["metrics"]], prepared_peak_kib=prepared_peak_kib,
        cold_peak_kib=cold_peak_kib, peak_kib=peak(), evalrs_path=evalrs.__file__,
    )), flush=True)


def affinity(physical_only):
    available = sorted(os.sched_getaffinity(0))
    if not physical_only:
        return available
    distinct = {}
    for cpu in available:
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((base / name).read_text().strip() for name in ("physical_package_id", "core_id"))
        distinct.setdefault(key, cpu)
    return list(distinct.values())


def concurrent_python(command, env, jobs, repeats):
    workers = [subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(jobs)]
    try:
        for index in range(repeats + 1):
            signal = "ready" if index == 0 else "trial-ready"
            for child in workers:
                ready, _, _ = select.select([child.stdout], [], [], 300)
                if not ready or child.stdout.readline().strip() != signal:
                    raise RuntimeError(f"Python worker failed before {signal}")
            for child in workers:
                child.stdin.write("go\n")
                child.stdin.flush()
        result = []
        for child in workers:
            output, _ = child.communicate(timeout=180)
            if child.returncode:
                raise RuntimeError(f"Python worker exited with {child.returncode}")
            result.append(json.loads(output))
        return result
    finally:
        for child in workers:
            if child.poll() is None:
                child.kill()
                child.wait()


class Campaign:
    def __init__(self, args):
        self.args = args
        self.output = args.output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.raw = self.output / "observations.jsonl"
        self.observed = set()
        if self.raw.exists():
            with self.raw.open("r+") as handle:
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    try:
                        self.observed.add(json.loads(line)["id"])
                    except json.JSONDecodeError:
                        if handle.read(1):
                            raise
                        handle.seek(offset)
                        handle.truncate()
        self.cores = affinity(True)
        self.logical = affinity(False)
        self.phases = self.output / "phase.txt"

    def stage(self, name):
        self.phases.write_text(f"{name}\n")
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name}, {len(self.observed)} observations saved", flush=True)

    def run(self, phase, scenario, threads, trial, *, seed=42, jobs=1, logical=False, cold_only=False, small_first=False):
        cpus = self.logical if logical else self.cores
        if max(1, threads) * jobs > len(cpus):
            return
        workload = scenario.workload
        directory = self.output / "datasets" / f"{workload.name}-{seed}"
        prepare(directory, workload, seed)
        oracle = json.loads((directory / "expected.json").read_text())
        metrics = scenario.metrics()
        expected = [oracle["scores"][metric] for metric in metrics]
        warmups = 0 if cold_only else self.args.warmups
        repeats = 0 if cold_only else self.args.repeats
        spec = dict(**asdict(scenario), metrics=metrics, synchronize=jobs > 1, small_first=small_first, warmups=warmups, repeats=repeats)
        env = dict(os.environ, RAYON_NUM_THREADS=str(max(1, threads)), EVALRS_PARALLEL_MIN_SAMPLES="0",
                   EVALRS_MULTILABEL_MIN_ROWS="0", EVALRS_MULTILABEL_REDUCTION=scenario.reduction,
                   EVALRS_MULTILABEL_BALANCE=scenario.balance, EVALRS_BENCH_LABEL_TYPE=scenario.layout,
                   EVALRS_BENCH_SMALL_FIRST=str(int(small_first)), EVALRS_MULTILABEL_DIAGNOSTICS="0",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        if threads:
            key = "EVALRS_MULTILABEL_MIN_ROWS" if workload.family == "multilabel" else "EVALRS_PARALLEL_MIN_SAMPLES"
            env[key] = str(scenario.minimum)
        affinity_command = ["taskset", "-c", ",".join(map(str, cpus))]
        for boundary in ("native", "python"):
            record = dict(phase=phase, scenario=asdict(scenario), seed=seed, threads=threads, jobs=jobs, cpus=cpus,
                          boundary=boundary, trial=trial, warmups=warmups, repeats=repeats, small_first=small_first)
            record_id = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:20]
            if record_id in self.observed:
                continue
            if phase == "stages" and boundary == "python":
                continue
            if boundary == "native":
                if workload.family == "multilabel" and scenario.layout not in ("default", "flat"):
                    continue
                binary = self.args.native if threads else self.args.native_sequential
                command = affinity_command + [str(binary), str(directory), workload.family, scenario.mode, str(workload.classes),
                           str(scenario.batch), ",".join(metrics), str(warmups), str(repeats), str(jobs)]
                if phase == "stages":
                    env["EVALRS_MULTILABEL_DIAGNOSTICS"] = "1"
                response = subprocess.run(command, env=env, text=True, capture_output=True, timeout=300, check=True)
                result = [json.loads(line) for line in response.stdout.splitlines()]
                if phase == "stages":
                    result[0]["multilabel_stages"] = [
                        dict(zip(("rows", "chunks", "worker_setup_sum_ns", "worker_count_sum_ns", "reduction_wall_ns"), map(int, line.split()[1:])))
                        for line in response.stderr.splitlines() if line.startswith("multilabel-stages ")
                    ]
            else:
                env["PYTHONPATH"] = str(self.args.wheel if threads else self.args.sequential_wheel)
                command = affinity_command + [sys.executable, __file__, "_worker", str(directory), json.dumps(spec)]
                if jobs > 1:
                    result = concurrent_python(command, env, jobs, repeats)
                else:
                    result = [json.loads(subprocess.check_output(command, env=env, text=True, timeout=300))]
                expected_wheel = self.args.wheel if threads else self.args.sequential_wheel
                for item in result:
                    if not Path(item["evalrs_path"]).resolve().is_relative_to(expected_wheel.resolve()):
                        raise RuntimeError(f"Loaded unexpected EvalRS build: {item['evalrs_path']}")
            for job in result:
                if len(job["scores"]) != len(expected) or not all(
                    math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12) for a, b in zip(job["scores"], expected)
                ):
                    raise RuntimeError(f"Score disagreement for {record}: {job['scores']} != {expected}")
            with self.raw.open("a") as handle:
                handle.write(json.dumps(dict(**record, id=record_id, result=result, observed=oracle["observed"],
                                             command=command, settings={k: v for k, v in env.items() if k.startswith(("EVALRS_", "RAYON_", "OPENBLAS_", "OMP_", "MKL_"))})) + "\n")
            self.observed.add(record_id)
            if len(self.observed) % 40 == 0:
                print(f"{phase}, {len(self.observed)} observations saved", flush=True)

    def grid(self, phase, cases, trials, seeds=(42,), **options):
        for seed in seeds:
            for trial in range(trials):
                order = list(cases)
                random.Random(37_941 + trial + seed).shuffle(order)
                for scenario, threads, logical in order:
                    self.run(phase, scenario, threads, trial, seed=seed, logical=logical, **options)

    def primary(self):
        configs = []
        for w in ANCHORS:
            cases = [Scenario(w), *(Scenario(w, "streaming", b) for b in BATCHES if b < w.samples)]
            configs += [(s, threads, threads > len(self.cores)) for s, threads in itertools.product(cases, THREADS)]
            if len(self.cores) < len(self.logical):
                configs += [(s, t, True) for s, t in itertools.product(cases, (0, 8)) if t <= len(self.cores)]
        return configs

    def crossover(self):
        observed = {}
        for line in self.raw.read_text().splitlines():
            row = json.loads(line)
            scenario = row["scenario"]
            if row["phase"] == "primary" and row["boundary"] == "python" and scenario["mode"] == "streaming":
                key = scenario["workload"]["name"], scenario["batch"], row["threads"]
                observed.setdefault(key, []).append(statistics.median(row["result"][0]["warm_ns"]))
        chosen = {}
        for w in ANCHORS:
            valid = [b for b in BATCHES if b < w.samples]
            wins = [b for b in valid if (w.name, b, 0) in observed and any(
                statistics.median(observed[w.name, b, t]) <= 0.95 * statistics.median(observed[w.name, b, 0])
                for t in (2, 4, 8) if (w.name, b, t) in observed
            )]
            center = valid.index(wins[0]) if wins else min(5, len(valid) - 1)
            chosen[w.name] = valid[max(0, center - 1):center + 2]
        write_json(self.output / "crossover_batches.json", chosen)
        return chosen

    def variations(self, crossover):
        configs = []
        def add(anchor, candidate, **kwargs):
            nearby = crossover[anchor.name]
            cases = [Scenario(candidate, **kwargs), *(Scenario(candidate, "streaming", b, **kwargs) for b in nearby if b < candidate.samples)]
            configs.extend((s, t, t > len(self.cores)) for s, t in itertools.product(cases, (0, 2, 4, 8, 16)))

        for anchor in (ANCHORS[0], ANCHORS[2]):
            for n in (1_000, 10_000, 100_000, 10_000_000):
                add(anchor, replace(anchor, name=f"{anchor.name}-n{n}", samples=n))
            for agreement in (-0.9, 0.9):
                add(anchor, replace(anchor, name=f"{anchor.name}-agreement{agreement}", agreement=agreement))
            for layout in ("int64", "strided", "list"):
                add(anchor, anchor, layout=layout)
            for profile in ("one", "macro"):
                add(anchor, anchor, profile=profile)
            neighbor = crossover[anchor.name][0]
            configs.extend((Scenario(anchor, "irregular", neighbor), t, False) for t in (0, 2, 4, 8))
        for classes in (3, 10, 1_000, 10_000):
            anchor = ANCHORS[2]
            add(anchor, replace(anchor, name=f"single-zipf-k{classes}", classes=classes, distribution="zipf"))
        for classes, distribution in ((2, "imbalanced"), (100, "uniform"), (10_000, "uniform")):
            anchor = ANCHORS[0 if classes == 2 else 2]
            add(anchor, replace(anchor, name=f"single-{distribution}-k{classes}", classes=classes, distribution=distribution))

        for anchor in (ANCHORS[5], ANCHORS[6], ANCHORS[7]):
            for layout in ("nested", "nested-e2e", "flat-e2e"):
                add(anchor, anchor, layout=layout)
            for profile in ("one", "macro"):
                add(anchor, anchor, profile=profile)
            neighbor = crossover[anchor.name][0]
            configs.extend((Scenario(anchor, "irregular", neighbor), t, False) for t in (0, 2, 4, 8))
        for name, anchor, axes in (
            ("multilabel-tiny", ANCHORS[5], {"samples": 1_000, "classes": 3, "active_labels": 1}),
            ("multilabel-million", ANCHORS[7], {"samples": 1_000_000, "active_labels": 3}),
            ("multilabel-wide-tiny", ANCHORS[6], {"samples": 1_000, "classes": 1_000_000, "active_labels": 1}),
            ("multilabel-heavy", ANCHORS[5], {"samples": 20_000, "classes": 100, "active_labels": 35}),
            ("multilabel-skewed-rows", ANCHORS[7], {"samples": 100_000, "row_skew": True}),
            ("multilabel-few", ANCHORS[7], {"active_labels": 1, "overlap": 0.05, "empty_rate": 0.5}),
            ("multilabel-high-overlap", ANCHORS[5], {"samples": 100_000, "overlap": 0.95, "empty_rate": 0.0}),
            ("multilabel-wide-imbalanced", ANCHORS[6], {"distribution": "imbalanced"}),
        ):
            candidate = replace(anchor, name=name, **axes)
            add(anchor, candidate)
            if "wide" in name or candidate.row_skew:
                add(anchor, candidate, reduction="touched", balance="active")
            if candidate.row_skew:
                add(anchor, candidate, balance="active")
        for anchor in (ANCHORS[6], ANCHORS[7]):
            add(anchor, anchor, reduction="touched")
            add(anchor, anchor, balance="active")
            add(anchor, anchor, reduction="touched", balance="active")
        return list(dict.fromkeys(configs))

    def verify_coverage(self):
        for w in (ANCHORS[0], ANCHORS[2], ANCHORS[5], ANCHORS[6]):
            small = replace(w, name=f"pilot-{w.name}", samples=1_003)
            for mode in ("one-shot", "streaming", "irregular"):
                for threads in (0, 1, 4):
                    self.run("pilot", Scenario(small, mode, 257), threads, 0)
            if small.family == "multilabel":
                self.run("pilot", Scenario(small, reduction="touched", balance="active"), 4, 0)
        self.run("pilot", Scenario(replace(ANCHORS[2], name="pilot-concurrent", samples=20_000)), 2, 0, jobs=2)
        self.run("pilot", Scenario(replace(ANCHORS[7], name="pilot-cold", samples=20_000), minimum=256), 4, 0,
                 cold_only=True, small_first=True)
        self.run("pilot", Scenario(replace(ANCHORS[2], name="pilot-int64", samples=1_003), layout="int64"), 4, 0)

    def launch(self):
        self.stage("pilot")
        self.verify_coverage()
        self.run("stages", Scenario(replace(ANCHORS[5], name="pilot-stages", samples=1_003)), 4, 0, cold_only=True)
        if self.args.pilot:
            self.stage("pilot complete")
            return
        self.stage("primary")
        self.grid("primary", self.primary(), self.args.trials)
        crossover = self.crossover()
        self.stage("stages")
        for w in (ANCHORS[5], ANCHORS[6], ANCHORS[7]):
            for reduction, balance in (("dense", "rows"), ("touched", "rows"), ("touched", "active")):
                for mode, batch in (("one-shot", w.samples), ("streaming", crossover[w.name][-1])):
                    for threads in (2, 4, 8):
                        self.run("stages", Scenario(w, mode, batch, reduction=reduction, balance=balance),
                                 threads, 0, cold_only=True)
        self.stage("variations")
        self.grid("variations", self.variations(crossover), 3)
        self.stage("confirmation")
        representatives = (ANCHORS[0], ANCHORS[2], ANCHORS[3], ANCHORS[5], ANCHORS[6], ANCHORS[7])
        cases = []
        for w in representatives:
            cases.extend((Scenario(w), t, False) for t in (0, 4, 8))
            for batch in crossover[w.name]:
                cases.extend((Scenario(w, "streaming", batch), t, False) for t in (0, 2, 4, 8))
        self.grid("confirmation", cases, 5, seeds=(1729, 6607))
        self.stage("cold")
        cases = []
        for w in (ANCHORS[0], ANCHORS[3], ANCHORS[6], ANCHORS[7]):
            small = replace(w, name=f"cold-small-{w.name}", samples=1_000)
            middle = crossover[w.name][0]
            cases.extend((s, t, False) for s, t in itertools.product(
                (Scenario(small), Scenario(w, "streaming", middle), Scenario(w)), (0, 1, 4, 8)
            ))
        self.grid("cold", cases, self.args.cold_trials, cold_only=True)
        self.grid("cold-delayed", [(Scenario(w, minimum=256), t, False) for w in representatives for t in (0, 4, 8)],
                  self.args.cold_trials, cold_only=True, small_first=True)
        self.stage("guarded")
        cases = []
        for w in representatives:
            for batch in (4_096, 16_384, 65_536, 131_072):
                if batch >= w.samples:
                    continue
                for minimum in (16_384, 65_536):
                    cases.extend((Scenario(w, "irregular", batch, minimum=minimum), t, False) for t in (0, 4, 8))
        self.grid("guarded", cases, 3)
        self.stage("concurrency")
        for trial in range(self.args.trials):
            settings = [(w, jobs, threads) for w in representatives for jobs, threads in
                        ((1, 0), (1, 8), (2, 0), (2, 4), (4, 0), (4, 2), (8, 0))]
            random.Random(799 + trial).shuffle(settings)
            for w, jobs, threads in settings:
                self.run("concurrency", Scenario(w), threads, trial, jobs=jobs)
        self.stage("complete")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        worker(*sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--native-sequential", type=Path, help="override the native binary for historical comparisons")
    parser.add_argument("--wheel", type=Path, required=True, help="directory containing the unpacked wheel")
    parser.add_argument("--sequential-wheel", type=Path, help="override the unpacked wheel for historical comparisons")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--cold-trials", type=int, default=20)
    options = parser.parse_args()
    options.native_sequential = options.native_sequential or options.native
    options.sequential_wheel = options.sequential_wheel or options.wheel
    for name in ("native", "native_sequential", "wheel", "sequential_wheel"):
        setattr(options, name, getattr(options, name).resolve())

    # Linux process locking prevents two runs writing the same checkpoint.
    import fcntl
    options.output.mkdir(parents=True, exist_ok=True)
    with (options.output / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign = Campaign(options)
        metadata = dict(
            arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(options).items()},
            anchors=[asdict(w) for w in ANCHORS], batches=BATCHES, threads=THREADS,
            physical_affinity=campaign.cores, logical_affinity=campaign.logical,
            python=sys.version, platform=list(os.uname()),
            hardware=subprocess.check_output(["lscpu"], text=True),
            binary_sha256={
                name: hashlib.file_digest(getattr(options, name).open("rb"), "sha256").hexdigest()
                for name in ("native", "native_sequential")
            },
        )
        old = options.output / "manifest.json"
        if old.exists():
            previous = json.loads(old.read_text())
            if previous["binary_sha256"] != metadata["binary_sha256"]:
                raise RuntimeError("The output already contains observations for different native builds")
        write_json(old, metadata)
        try:
            campaign.launch()
        except BaseException:
            campaign.stage("failed")
            raise


if __name__ == "__main__":
    main()
