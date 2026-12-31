# EvalRS

EvalRS is a Rust-powered Python package for single-label classification, sparse multilabel classification, regression, categorical probability evaluation, and exact binary ranking. It supports one-shot evaluation, streaming batches, and merging worker states.

See the [implemented metrics by task](docs/metrics.md) for the metric names and Python entry points.

## Development setup

Install a stable Rust toolchain with `rustfmt` and `clippy`, CPython 3.10 or later, and `uv`. From the project root:

```sh
uv sync --locked
uv run --no-sync python -c "import evalrs; print(evalrs.__version__)"
```

If you are using the toolchain installed locally in this workspace, run the following from the project root before running the build commands:

```sh
export RUSTUP_HOME="$PWD/.dev-tools/rustup"
export CARGO_HOME="$PWD/.dev-tools/cargo"
export UV_CACHE_DIR="$PWD/.dev-tools/uv-cache"
export PATH="$CARGO_HOME/bin:$PATH"
```

After changes to the Rust code, rebuild the editable Python extension with `uv run --no-sync maturin develop --locked`.

## Python API

Map external labels to integer IDs from `0` through `num_classes - 1`. Reuse the same mapping and class count for every batch and worker state. Each prediction is paired with the reference at the same position. Scores are returned in metric request order. See the [metric contract](docs/metric_semantics.md) for all metric names, formulas, averaging policies, and undefined scores.

### One-shot single-label evaluation with NumPy

```python
import numpy as np

from evalrs import evaluate

scores = evaluate(
    predictions=np.array([0, 1, 2, 1], dtype=np.int32),
    references=np.array([0, 2, 2, 1], dtype=np.int64),
    metrics=["accuracy", "recall_weighted"],
    num_classes=3,
)
assert scores == {"accuracy": 0.75, "recall_weighted": 0.75}
```

`evaluate` and `Evaluator.update` also accept lists and tuples of Python integers. The NumPy path requires standard GIL-enabled CPython and one-dimensional arrays of native-endian signed `int32` or `int64`. EvalRS can borrow aligned contiguous arrays during the call and copies strided or unaligned arrays when needed. Prevent concurrent mutation of either input or any alias during the call, including mutation by native writers.

### One-shot sparse multilabel evaluation

Supply a list or tuple of rows, with distinct label IDs within each row. Empty rows represent empty label sets. If your data already uses a flat layout, pass the class indices and row offsets as four inputs. Each can be a list, tuple, or one-dimensional NumPy array of native-endian signed `int32` or `int64`. Each offset sequence starts at zero, is nondecreasing, and ends at the number of indices on that side. Repeated offsets encode empty rows.

```python
from evalrs import evaluate_multilabel, evaluate_multilabel_sparse

nested = evaluate_multilabel(
    predictions=[[0, 2], []],
    references=[[0], []],
    metrics=["subset_accuracy"],
    num_classes=3,
)
flat = evaluate_multilabel_sparse(
    prediction_indices=[0, 2],
    prediction_offsets=[0, 2, 2],
    reference_indices=[0],
    reference_offsets=[0, 1, 1],
    metrics=["subset_accuracy"],
    num_classes=3,
)
assert nested == flat == {"subset_accuracy": 0.5}
```

`evaluate_multilabel_sparse` and `MultilabelEvaluator.update_sparse` copy NumPy values into native-width Rust buffers. The array path requires standard GIL-enabled CPython. Strided or unaligned arrays are copied in logical order, and callers must prevent concurrent mutation of the inputs or their aliases during the call.

For binary SciPy CSR indicators, pass `prediction.indices`, `prediction.indptr`, `reference.indices`, and `reference.indptr` with `num_classes` set to the common column count. Each stored coordinate represents a present label, regardless of its data value. Remove stored zeros if they represent absence, and resolve any duplicate coordinates before passing the buffers. Both matrices must have paired rows and the same column mapping.

### Stream batches

Use `Evaluator` for single-label batches and `MultilabelEvaluator` for multilabel batches. A multilabel evaluator accepts nested and flat batches in the same state. Offsets start at zero within each flat batch. Calling `compute()` leaves the state available for further updates.

```python
from evalrs import MultilabelEvaluator

evaluator = MultilabelEvaluator(metrics=["subset_accuracy"], num_classes=3)
evaluator.update(predictions=[[0, 2]], references=[[0]])
evaluator.update_sparse(
    prediction_indices=[],
    prediction_offsets=[0, 0],
    reference_indices=[],
    reference_offsets=[0, 0],
)
assert evaluator.compute() == {"subset_accuracy": 0.5}
```

### Regression

`evaluate_regression` accepts paired one-dimensional inputs and optional nonnegative `sample_weight`. It supports `mae`, `mse`, `rmse`, `r2`, `explained_variance`, `mean_error`, `max_error`, `mape`, and `pearson`. Signed error is prediction minus reference, and MAPE is a relative fraction.

```python
from evalrs import RegressionEvaluator, evaluate_regression

metrics = ["mae", "mse", "rmse", "r2"]
scores = evaluate_regression(
    predictions=[1.0, 3.0, 2.0],
    references=[1.0, 2.0, 3.0],
    metrics=metrics,
)

evaluator = RegressionEvaluator(metrics=metrics)
evaluator.update(predictions=[1.0, 3.0], references=[1.0, 2.0])
evaluator.update(predictions=[2.0], references=[3.0])
assert abs(evaluator.compute()["rmse"] - scores["rmse"]) < 1e-12

weighted = RegressionEvaluator(["max_error", "mape", "pearson"])
weighted.update([1.0, 3.0, 2.0], [1.0, 2.0, 4.0], sample_weight=[1.0, 2.0, 0.0])
assert weighted.compute()["max_error"] == 1.0
```

Streaming shards with different metric requests can merge when their weight modes and retained statistics are compatible. Set `extended=True` on an unweighted shard with a legacy metric list if an extended evaluator needs to merge it. [Regression contract](docs/regression_contract.md)

### Merge worker states in one process

```python
from evalrs import Evaluator

worker_a = Evaluator(metrics=["accuracy"], num_classes=3)
worker_b = Evaluator(metrics=["accuracy"], num_classes=3)
worker_a.update(predictions=[0, 1], references=[0, 2])
worker_b.update(predictions=[2, 1], references=[2, 1])

worker_a.merge(worker_b)
assert worker_a.compute() == {"accuracy": 0.75}
assert worker_b.compute() == {"accuracy": 1.0}
```

`merge` unconditionally adds all observations from the source state. The receiving evaluator keeps its own metric plan, and the source remains available for reuse. Merge disjoint shards to count each sample once. If you merge the same shard twice, it counts twice. Multilabel sample Jaccard and sample F1 add floating-point scores, so merge grouping can change the last digits. Compare merged scores within a tolerance, for example `rel_tol=1e-10` and `abs_tol=1e-12`.

## Parallel evaluation

The standard build includes Rayon and runs sequentially by default. To enable parallel counting for single-label updates of at least 65,536 samples, set these variables before starting Python:

```sh
export EVALRS_PARALLEL_MIN_SAMPLES=65536
export RAYON_NUM_THREADS=4
```

The cutoff applies to each batch that builds per-class counts, including streaming updates. One-shot requests for only `accuracy`, `recall_weighted`, or both count matches sequentially. Leave `EVALRS_PARALLEL_MIN_SAMPLES` unset or set it to `0` for sequential single-label evaluation. The Rayon pool starts lazily when an eligible update needs it. Multilabel evaluation has a separate experimental runtime setting, `EVALRS_MULTILABEL_MIN_ROWS`, and remains sequential by default. See the [threading benchmarks](benchmarks/threading_campaign.md) for the workloads behind these settings.

For multiprocessing with parallel evaluation, use the `spawn` start method or `forkserver` where available so workers can initialize their own Rayon pools. On Unix, a child created with `fork` runs EvalRS sequentially if an ancestor has already entered EvalRS's parallel configuration, even if its cutoff kept the pool from starting. Configure worker process and Rayon thread counts together to avoid oversubscribing CPUs. This fallback covers EvalRS's cached settings and pool. Other libraries' thread pools and locks follow their own multiprocessing rules.

## Checks

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
uv run --no-sync pytest
```

The standalone Rust library lives in `crates/evalrs-core`. The PyO3 module in `crates/evalrs-python` exposes the core to the public package in `python/evalrs`. The installation test checks that the imported native engine and the Python package report the same version.
