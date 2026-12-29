import csv
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import pytest

from benchmarks import threading_campaign as campaign
from benchmarks import threading_summary as summary


@pytest.mark.parametrize("changed", ["native", "wheel", "runner", "environment"])
def test_resume_rejects_changed_provenance(tmp_path, monkeypatch, changed):
    native = tmp_path / "native"
    native.write_bytes(b"native build A")
    wheel = tmp_path / "wheel"
    package = wheel / "evalrs"
    package.mkdir(parents=True)
    (package / "__init__.py").write_bytes(b"package")
    extension = package / "_native.so"
    extension.write_bytes(b"Python build A")
    output = tmp_path / "campaign"
    output.mkdir()
    args = SimpleNamespace(
        native=native, native_sequential=native, wheel=wheel, sequential_wheel=wheel,
        warmups=1, repeats=2, trials=2, cold_trials=2, output=output,
    )
    monkeypatch.setattr(campaign, "affinity", lambda physical: [0] if physical else [0, 1])
    monkeypatch.setattr(campaign, "capture_tool_version", lambda command: "test-toolchain")

    metadata = campaign.campaign_metadata(args)
    campaign.ensure_manifest(output, metadata)
    manifest = output / "manifest.json"
    original = manifest.read_bytes()
    observations = output / "observations.jsonl"
    observations.write_bytes(b'{"id":"A"}\n{"truncated"')

    # Importing the benchmark or wheel may populate bytecode caches on the first run.
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "module.pyc").write_bytes(b"cache")
    campaign.ensure_manifest(output, campaign.campaign_metadata(args))
    assert manifest.read_bytes() == original

    if changed == "native":
        native.write_bytes(b"native build B")
    elif changed == "wheel":
        extension.write_bytes(b"Python build B")
    elif changed == "runner":
        monkeypatch.setattr(campaign, "PROTOCOL_VERSION", campaign.PROTOCOL_VERSION + 1)
    else:
        monkeypatch.setenv("OMP_PROC_BIND", "changed")

    with pytest.raises(RuntimeError, match="provenance changed"):
        campaign.ensure_manifest(output, campaign.campaign_metadata(args))
    assert manifest.read_bytes() == original
    assert observations.read_bytes() == b'{"id":"A"}\n{"truncated"'


def test_resume_rejects_observations_without_a_manifest(tmp_path):
    (tmp_path / "observations.jsonl").write_text('{"id":"A"}\n')
    with pytest.raises(RuntimeError, match="without a provenance manifest"):
        campaign.ensure_manifest(tmp_path, {"identity": {}})
    assert not (tmp_path / "manifest.json").exists()


def test_resume_repairs_complete_tail_and_rejects_foreign_observations(tmp_path):
    metadata = {
        "fingerprint": "expected",
        "identity": {
            "physical_affinity": [0], "logical_affinity": [0], "protocol": 2,
            "runner_sha256": {}, "dependencies": {"numpy": "test"},
        },
    }
    args = SimpleNamespace(output=tmp_path)
    observations = tmp_path / "observations.jsonl"
    record = '{"campaign": "expected", "id": "A"}'
    observations.write_text(record)
    assert campaign.Campaign(args, metadata).observed == {"A"}
    assert observations.read_text() == record + "\n"

    foreign = '{"campaign": "different", "id": "B"}'
    observations.write_text(record + "\n" + foreign)
    with pytest.raises(RuntimeError, match="belongs to a different benchmark campaign"):
        campaign.Campaign(args, metadata)
    assert observations.read_text() == record + "\n" + foreign


def test_cached_dataset_checks_settings_and_input_content(tmp_path):
    workload = campaign.Workload("toy", "single", 2, 2)
    generator = {"protocol": campaign.PROTOCOL_VERSION}
    paths = {name: tmp_path / f"{name}.bin" for name in ("predictions", "references")}
    for path in paths.values():
        path.write_bytes(bytes(8))
    oracle = {
        "dataset": {"workload": asdict(workload), "seed": 42, "generator": generator},
        "array_sha256": {name: campaign.file_sha256(path) for name, path in paths.items()},
        "scores": {"accuracy": 1.0},
        "observed": {},
    }
    campaign.write_json(tmp_path / "expected.json", oracle)

    assert campaign.prepare(tmp_path, workload, 42, generator) == oracle
    with pytest.raises(RuntimeError, match="Dataset provenance mismatch"):
        campaign.prepare(tmp_path, replace(workload, classes=3), 42, generator)
    paths["references"].write_bytes(bytes([1]) + bytes(7))
    with pytest.raises(RuntimeError, match="Dataset provenance mismatch"):
        campaign.prepare(tmp_path, workload, 42, generator)


def test_crossover_compares_the_same_affinity_and_workload_configuration():
    workload = campaign.ANCHORS[0]
    scenario = campaign.Scenario(workload, "streaming", 128)
    physical = [0, 1, 2, 3]
    logical = [*physical, 4, 5, 6, 7]

    def row(cpus, threads, latency, *, case=scenario, seed=42, jobs=1):
        return dict(
            phase="primary", boundary="python", scenario=asdict(case), seed=seed, jobs=jobs,
            cpus=cpus, threads=threads, result=[{"warm_ns": [latency]}],
        )

    records = [
        row(physical, 0, 100),
        row(physical, 4, 80),
        row(logical, 0, 100),
        row(logical, 4, 140),
        row(physical, 4, 150, case=replace(scenario, layout="int64")),
        row(physical, 4, 150, seed=1729),
        row(physical, 4, 150, jobs=2),
    ]
    assert campaign.select_crossover(records, (workload,), physical) == {workload.name: [128, 1024]}
    assert campaign.select_crossover(records, (workload,), logical) == {
        workload.name: [16384, 32768, 65536]
    }


def test_summary_leaves_unmeasured_one_shot_update_stages_blank(tmp_path):
    scenario = campaign.Scenario(campaign.ANCHORS[0], profile="cached")
    record = dict(
        phase="primary", boundary="native", scenario=asdict(scenario), seed=42, jobs=1,
        cpus=[0], threads=0, campaign="campaign", dataset_id="dataset",
        result=[dict(
            cold_ns=100, warm_ns=[80, 90], cold_update_ns=None, warm_update_ns=[None, None],
            peak_kib=100, prepared_peak_kib=80, cold_peak_kib=90,
        )],
    )
    (tmp_path / "observations.jsonl").write_text(json.dumps(record) + "\n")
    (tmp_path / "phase.txt").write_text("complete\n")

    summary.summarize(tmp_path)
    with (tmp_path / "summary.csv").open(newline="") as handle:
        (row,) = list(csv.DictReader(handle))
    assert row["cold_update_ms"] == ""
    assert row["warm_update_ms"] == ""
    assert float(row["warm_ms"]) == pytest.approx(85 / 1e6)
