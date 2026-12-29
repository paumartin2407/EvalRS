import multiprocessing
import os
from pathlib import Path
import subprocess
import sys

import evalrs
import pytest


DOMAINS = ("classification", "multilabel")


def _evaluate(domain, repeats=512):
    if domain == "classification":
        scores = evalrs.evaluate(
            [0, 1] * repeats, [0, 0] * repeats, ["f1_macro"], num_classes=2
        )
        assert scores == {"f1_macro": 1 / 3}
    else:
        scores = evalrs.evaluate_multilabel(
            [[0], [1]] * repeats, [[0], [0]] * repeats, ["f1_micro"], num_classes=2
        )
        assert scores == {"f1_micro": 0.5}


def _thread_count():
    tasks = Path("/proc/self/task")
    if sys.platform == "linux" and tasks.is_dir():
        return len(list(tasks.iterdir()))


def _check_workers(before, parallel):
    if before is not None:
        expected_workers = 2 if parallel else 0
        assert _thread_count() == before + expected_workers


def _child(parallel):
    before = _thread_count()
    for domain in DOMAINS:
        _evaluate(domain)
    _check_workers(before, parallel)


def _launch_child(method, initial_domain):
    before = _thread_count()
    if initial_domain == "config-only":
        _evaluate("classification", repeats=1)
    elif initial_domain in DOMAINS:
        _evaluate(initial_domain)
    _check_workers(before, initial_domain in DOMAINS)

    child = multiprocessing.get_context(method).Process(
        target=_child, args=(method == "spawn" or initial_domain == "cold",)
    )
    child.start()
    try:
        child.join(timeout=8)
        assert not child.is_alive(), f"{method} child timed out"
        assert child.exitcode == 0, f"{method} child exit code was {child.exitcode}"
    finally:
        if child.is_alive():
            child.kill()
            child.join(timeout=2)


def _run_isolated(method, initial_domain):
    result = subprocess.run(
        [sys.executable, __file__, method, initial_domain],
        env={
            **os.environ,
            "EVALRS_PARALLEL_MIN_SAMPLES": "4",
            "EVALRS_MULTILABEL_MIN_ROWS": "4",
            "RAYON_NUM_THREADS": "2",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="requires fork"
)
@pytest.mark.parametrize("initial_domain", DOMAINS)
def test_fork_after_parallel_evaluation_falls_back_to_sequential(initial_domain):
    _run_isolated("fork", initial_domain)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="requires fork"
)
def test_fork_before_evaluation_can_start_its_own_pool():
    _run_isolated("fork", "cold")


@pytest.mark.skipif(
    sys.platform != "linux" or not Path("/proc/self/task").is_dir(),
    reason="requires fork and Linux thread counts",
)
def test_fork_after_config_without_a_pool_falls_back_to_sequential():
    _run_isolated("fork", "config-only")


def test_spawn_after_parallel_evaluation_can_start_its_own_pool():
    _run_isolated("spawn", "classification")


if __name__ == "__main__":
    _launch_child(*sys.argv[1:])
