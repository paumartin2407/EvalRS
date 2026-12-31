# EvalRS benchmark methodology

## Shared protocol for multiclass and sparse multilabel

- Use the release extension. Install SciPy and scikit-learn as benchmark-only dependencies in a dedicated environment or a uv dependency overlay. Record the platform, CPU, interpreter, Rust toolchain, EvalRS, NumPy, SciPy, and scikit-learn versions, along with the command and any thread or CPU-affinity settings.
- Generate the workload once per process from a recorded seed. The Python harnesses use `numpy.random.default_rng`. Reuse those inputs and the same metric profile across comparable paths. Record sample and class counts, label distribution, and the batch size for streaming. For multilabel, also report active labels per row, prediction/reference overlap, and empty rows. Keep workload generation outside steady-state and conversion timings. [Sparse multilabel harness and results](multilabel.md)
- Check scores against an independent reference before timing. Use the averaging, absent-class, empty-input, and undefined-score policy in the metric contract. Compare within a stated tolerance, using `rtol=1e-10` and `atol=1e-12` by default. Report semantic adjustments and any metrics outside a particular baseline's supported API. [Metric contract](../docs/metric_semantics.md)
- Run untimed warmups and multiple measured repeats, with one warmup and three repeats as the common defaults. Report median wall-clock latency using a monotonic clock and throughput as samples divided by that median. Conversion-only throughput uses the same sample count. Record repeat and warmup counts. Use single-threaded numerical library settings where available and run headline timing commands separately to reduce contention.
- Report one-shot and streaming independently. Create fresh state for each streaming invocation, include all updates and final scoring, and exclude creation of batch containers for prebuilt-input scenarios. Label input conversion or packing as a separate boundary. A ready-input Python API call includes binding and validation. Reserve native-only terminology for measurements within the Rust harness.
- Measure peak process RSS for each reported memory scenario in a fresh subprocess with the same seed. Load the benchmark dependencies, prepare only the inputs needed by that scenario, and execute it once. On Linux read `VmHWM` from `/proc/self/status` (KiB). This resets across exec, whereas `ru_maxrss` may retain the parent's pre-exec peak. On macOS read `resource.getrusage(RUSAGE_SELF).ru_maxrss` (bytes). Normalize to MiB and report memory as unavailable if the relevant interface cannot supply it. This absolute peak includes imports, input generation and preparation, and the operation itself. It excludes the parent. Keep correctness checks and timing repeats outside the peak process.
- Report path, workload dimensions, mode, batch size, latency boundary, median latency, sample throughput, and peak RSS scope. Keep conclusions tied to the measured machine and workloads. Numerical agreement is a verification gate. Speed ratios are observations.

## Release setup

Run from the project root using the Rust and uv setup in the main project README. Keep the environment dedicated to benchmark work while rebuilding the editable extension.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv sync --locked
uv run --no-sync maturin develop --release --locked
uv run --no-sync --with scikit-learn --with scipy python benchmarks/classification.py --help
```

## Python multiclass harness

| Preset | Samples | Configured classes | Streaming batch size |
| --- | ---: | ---: | ---: |
| `small` (default) | 1,000 | 10 | 128 |
| `medium` | 100,000 | 100 | 10,000 |
| `large` | 10,000,000 | 1,000 | 100,000 |

Use `--samples`, `--classes`, and `--batch-size` to override a preset. For a two-class run, pass `--classes 2`. Select `one` for accuracy, `weighted-recall` for weighted recall, `cached` for both, `macro` for macro precision/recall/F1, or `all` for all ten scores. The default profile is `all`. Select `one-shot`, `streaming`, or `both` with `--mode`. The two sides are generated independently. The `imbalanced` distribution replaces 90% of draws on each side with class 0. Use `--check-only` for numerical verification without timing.

| Path | Timed boundary |
| --- | --- |
| Independent scikit-learn | Individual calls on ready int32 arrays. For PRF, use precomputed labels observed in either input and set `zero_division=0`. |
| Grouped scikit-learn | One per-class PRF call and reductions across the returned scores/support when requested, plus the same calls for the other metrics as the independent path. Both paths account for undefined MCC and kappa outside the individual metric calls and use scikit-learn's reference-supported balanced accuracy. |
| Fused NumPy | For trusted in-range labels, compute supports and true positives using `bincount` on ready int64 arrays or batch views, sum per-batch counts in streaming mode, and derive the scores. Match-only profiles count matches directly on ready int32 arrays. |
| EvalRS lists | Ready lists or ready lists per batch. The API still converts and validates their entries. |
| EvalRS lists, end to end | Convert both ready arrays with `tolist()` and call the API. Streaming performs the list conversion once per batch. |
| EvalRS contiguous NumPy | Ready C-contiguous int32 or int64 arrays. Timed calls include binding and validation. |
| EvalRS NumPy copy path | Ready positive-stride int32 views with gaps between elements, copied inside the adapter. Creation of the strided views is setup. |
| List preparation | Two `tolist()` calls on ready int32 arrays. |

EvalRS one-shot calls `evaluate`, including input validation and scoring. One-shot match-only profiles use scalar match counts. Streaming includes evaluator construction, each update with full class counts, and final score calculation. Slicing ready batches is setup. NumPy's streaming baseline similarly starts with empty aggregate counts each invocation. Compare like dtypes when isolating kernel costs and account for precomputed scikit-learn class metadata and trusted NumPy inputs. The peak RSS subprocess for each row also includes imports, canonical array generation, and that row's specific setup. Each run prints the protocol, runner and extension hashes, versions, affinity, and thread settings.

The following commands reproduce the sequential runs from the project root after the release setup. The Linux timing runs used CPU 6 via `taskset -c 6`. Use a CPU in the current affinity mask if CPU 6 is unavailable, or omit `taskset` on platforms without it.

```sh
uv run --no-sync --with scikit-learn --with scipy taskset -c 6 python benchmarks/classification.py --seed 42 --repeats 2
uv run --no-sync --with scikit-learn --with scipy taskset -c 6 python benchmarks/classification.py --samples 1000000 --classes 100 --batch-size 16384 --seed 42 --distribution imbalanced --profile all
uv run --no-sync --with scikit-learn --with scipy taskset -c 6 python benchmarks/classification.py --samples 1000000 --classes 100 --batch-size 16384 --seed 42 --distribution imbalanced --profile one --mode one-shot
uv run --no-sync --with scikit-learn --with scipy taskset -c 6 python benchmarks/classification.py --samples 1000000 --classes 100 --batch-size 16384 --seed 42 --distribution imbalanced --profile macro --mode streaming
```

## Historical sequential Python results

The release-wheel runs used an AMD Ryzen AI 7 350 on x86-64 Linux, affinity CPU 6, and one numerical-library thread. Versions were CPython 3.13.18, rustc 1.101.0, EvalRS 0.1.0, NumPy 2.5.5, SciPy 1.18.1, and scikit-learn 1.10.0. All runs used seed 42 and one untimed warmup. Every numerical check passed. Peak RSS is one isolated Linux `VmHWM` observation per row, including imports and preparation. The small test's RSS is dominated by that process scope.

On the 1,000,000-sample all-ten workload, grouped scikit-learn cut median one-shot time from 365.087 to 142.446 ms. Fused NumPy took 6.798 ms and EvalRS on ready int32 arrays took 2.172 ms. Streaming ready int32 at batch size 16,384 took 2.287 ms against 6.802 ms for fused NumPy. The one-shot strided copy path took 2.737 ms and peaked at 142.51 MiB, compared with 128.15 MiB for ready contiguous int32. Preparing both lists took 4.515 ms separately. Ready lists took 12.693 ms, and the one-shot list path including conversion took 18.925 ms.

The historical accuracy-only workload had a different ordering. The direct NumPy match count took 0.116 ms and the ready-int32 EvalRS call took 2.224 ms under the former full-accumulator one-shot implementation. The current one-shot path validates labels and uses match counts. Python measurements include their API boundaries and do not estimate the Rust accumulation share.


### All ten metrics, 1,000,000 samples and 100 classes

Imbalanced labels, three repeats, streaming batch size 16,384.

| Mode | Path | Median (ms) | Million samples/s | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: |
| one-shot | `sklearn-independent` | 365.0868 | 2.74 | 159.37 |
| one-shot | `sklearn-grouped` | 142.4464 | 7.02 | 159.18 |
| one-shot | `fused-numpy` | 6.7975 | 147.11 | 142.09 |
| one-shot | `evalrs-list` | 12.6928 | 78.79 | 153.66 |
| one-shot | `evalrs-list-e2e` | 18.9250 | 52.84 | 153.81 |
| one-shot | `evalrs-numpy-int32` | 2.1718 | 460.46 | 128.15 |
| one-shot | `evalrs-numpy-int64` | 2.1848 | 457.71 | 134.58 |
| one-shot | `evalrs-numpy-copy-i32` | 2.7368 | 365.38 | 142.51 |
| streaming | `fused-numpy` | 6.8021 | 147.01 | 135.05 |
| streaming | `evalrs-list` | 10.0623 | 99.38 | 134.89 |
| streaming | `evalrs-list-e2e` | 14.7907 | 67.61 | 128.38 |
| streaming | `evalrs-numpy-int32` | 2.2867 | 437.32 | 127.98 |
| streaming | `evalrs-numpy-int64` | 2.2666 | 441.19 | 134.84 |
| streaming | `evalrs-numpy-copy-i32` | 2.7881 | 358.67 | 135.23 |
| preparation | `tolist-pair` | 4.5151 | 221.48 | 134.85 |

### Accuracy only, 1,000,000 samples and 100 classes

Imbalanced labels, three repeats, one-shot.

| Mode | Path | Median (ms) | Million samples/s | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: |
| one-shot | `sklearn-independent` | 9.9508 | 100.49 | 128.43 |
| one-shot | `sklearn-grouped` | 9.9646 | 100.36 | 128.12 |
| one-shot | `fused-numpy` | 0.1155 | 8654.56 | 128.29 |
| one-shot | `evalrs-list` | 12.7845 | 78.22 | 154.15 |
| one-shot | `evalrs-list-e2e` | 18.1262 | 55.17 | 154.15 |
| one-shot | `evalrs-numpy-int32` | 2.2239 | 449.66 | 128.16 |
| one-shot | `evalrs-numpy-int64` | 2.2149 | 451.48 | 134.74 |
| one-shot | `evalrs-numpy-copy-i32` | 2.8152 | 355.22 | 142.57 |
| preparation | `tolist-pair` | 4.5251 | 220.99 | 134.68 |

### Macro precision, recall, and F1, 1,000,000 samples and 100 classes

Imbalanced labels, three repeats, streaming batch size 16,384.

| Mode | Path | Median (ms) | Million samples/s | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: |
| streaming | `fused-numpy` | 6.8214 | 146.60 | 135.41 |
| streaming | `evalrs-list` | 10.1244 | 98.77 | 134.89 |
| streaming | `evalrs-list-e2e` | 14.7679 | 67.71 | 128.39 |
| streaming | `evalrs-numpy-int32` | 2.2410 | 446.22 | 128.12 |
| streaming | `evalrs-numpy-int64` | 2.2395 | 446.53 | 135.12 |
| streaming | `evalrs-numpy-copy-i32` | 2.8026 | 356.81 | 135.00 |
| preparation | `tolist-pair` | 6.3270 | 158.05 | 134.64 |

### All ten metrics, 1,000 samples and 10 classes

Uniform labels, two repeats, streaming batch size 128.

| Mode | Path | Median (ms) | Million samples/s | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: |
| one-shot | `sklearn-independent` | 6.3452 | 0.16 | 112.56 |
| one-shot | `sklearn-grouped` | 1.9389 | 0.52 | 112.97 |
| one-shot | `fused-numpy` | 0.0266 | 37.66 | 112.18 |
| one-shot | `evalrs-list` | 0.0121 | 82.59 | 112.22 |
| one-shot | `evalrs-list-e2e` | 0.0172 | 58.27 | 111.91 |
| one-shot | `evalrs-numpy-int32` | 0.0023 | 428.36 | 111.95 |
| one-shot | `evalrs-numpy-int64` | 0.0025 | 404.94 | 112.08 |
| one-shot | `evalrs-numpy-copy-i32` | 0.0033 | 302.43 | 112.18 |
| streaming | `fused-numpy` | 0.0430 | 23.23 | 112.04 |
| streaming | `evalrs-list` | 0.0173 | 57.85 | 112.07 |
| streaming | `evalrs-list-e2e` | 0.0214 | 46.68 | 112.22 |
| streaming | `evalrs-numpy-int32` | 0.0057 | 175.73 | 111.71 |
| streaming | `evalrs-numpy-int64` | 0.0056 | 180.00 | 112.06 |
| streaming | `evalrs-numpy-copy-i32` | 0.0081 | 123.61 | 112.24 |
| preparation | `tolist-pair` | 0.0081 | 122.84 | 112.04 |

## Native multiclass stages

The standalone harness measures prebuilt `i32` slices in release mode. `--workflow one-shot` measures the complete `ClassificationPlan::evaluate_labels` call, including validation, any internal accumulator setup and teardown, and scoring. `--workflow accumulator` measures the full-accumulator control on the same batch, with separate construction, total validation/counting, and finalization timings. `streaming` measures multiple updates into one accumulator, `shard-merge` measures updates and merges for separate shards, and `isolated` measures merge and finalization from populated state. `all` runs each boundary. Input generation, plan parsing and verification are outside the timed regions. Compare the production path and its full-accumulator control with `--profile cached`. Run them in separate processes to observe each process peak RSS, which includes preparation and checks.

```sh
taskset -c 6 cargo bench -p evalrs-core --bench classification --locked -- \
  --samples 1000000 --classes 100 --batch-size 16384 --distribution imbalanced \
  --profile all --seed 42 --warmups 3 --repeats 9
taskset -c 6 cargo bench -p evalrs-core --bench classification --locked -- \
  --samples 10000000 --classes 1000 --batch-size 131072 --distribution imbalanced \
  --profile all --seed 42 --warmups 2 --repeats 5
for profile in one weighted-recall cached macro all; do
  taskset -c 6 cargo bench -p evalrs-core --bench classification --locked -- \
    --samples 1000 --classes 10 --batch-size 256 --distribution uniform \
    --profile "$profile" --seed 42 --warmups 1 --repeats 2
done
```

The historical runs used rustc 1.101.0 on Linux x86-64 on an AMD Ryzen AI 7 350, pinned to logical CPU 6. The native harness generates its own seeded inputs with SplitMix64. Predictions and references are drawn independently, with 90% probability of class 0 in the imbalanced case. The staged workflows start with a fresh accumulator. A separate merge measurement starts with an independently populated destination and a reusable source. The validation checks compare all three count vectors and both cached counts with an independent count, and verify that production and staged scores agree.

The 1,000,000-sample, 100-class, all-ten run measured these medians. Direct streaming updates one state. Sharded streaming constructs, updates, and merges each shard. Each total is the median of per-repeat sums of its timed stages. Validation/counting share is the median of the paired stage-to-total ratios.

| Workflow | Construct ms | Validate and count ms | Compute ms | Merge ms | Staged total ms | Samples/s | Count share | 4× count upper bound | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full accumulator batch | 0.000070 | 2.178493 | 0.000581 | — | 2.179374 | 458,847,357 | 99.97% | 3.996× | 10.17 |
| Direct streaming | 0.000051 | 2.213469 | 0.000832 | — | 2.214361 | 451,597,549 | 99.96% | 3.995× | 10.13 |
| Sharded streaming | 0.003564 | 2.214907 | 0.000902 | 0.003566 | 2.223042 | 449,834,056 | 99.64% | 3.957× | 10.16 |

The isolated merge median was 0.201 µs. The parsed plan with only accuracy and weighted recall took 0.030 µs from populated stats. At 10,000,000 samples and 1,000 classes, the staged totals were 21.503 ms for the full accumulator batch, 22.375 ms for direct streaming, and 22.241 ms for sharded streaming. Their validation/counting shares were 99.97%, 99.97%, and 99.76%. The 10-million-sample process peaked at 78.9 MiB across all workflows.

For corresponding current RSS measurements, rerun the first command in separate processes, appending one of `--workflow accumulator`, `--workflow streaming`, or `--workflow shard-merge` each time. The Linux `VmHWM` in KiB covers the native benchmark process, including prebuilt inputs, independent checks, warmups, and repeats. The historical table combines the stage medians from one run with RSS from three separate runs.

The Amdahl estimate uses `1 / ((1 − f) + f / 4)`, where `f` is the validation/counting share. It assumes a hypothetical 4× acceleration of that entire stage and excludes added threading overhead. It is an upper bound for these staged native measurements. Python API latency and binding overhead are measured separately in the Python baseline.

## Sequential baseline handoff to task C

The million-sample and ten-million-sample imbalanced workloads provide native validation/counting baselines. The million-sample Python all-ten runs record the contiguous int32 and int64 API times, the strided copy path, and the prebuilt and end-to-end sequence times with scenario-specific process peaks. The harnesses generate their inputs independently. Use the same harness and workload for sequential and parallel measurements. From Python, retain the input-path timing boundaries when comparing any actual speedup with the native Amdahl estimate.

## Experimental Rayon follow-up

The [Rayon multiclass report](classification_parallel.md) compares one, two, four, and eight threads against the sequential path, including streaming crossover and peak process RSS. It documents the opt-in prototype and its measured limits.

The [broader threading campaign](threading_campaign.md) covers binary, multiclass, and multilabel workloads, cold starts, and concurrent-job throughput.

## Binary ranking

After the release setup above, run a continuous-score workload and a tied,
strided workload from the repository root.

```sh
uv run --no-sync --with scikit-learn python benchmarks/binary_ranking.py \
  --samples 100000 --batch-size 8192 --seed 42
uv run --no-sync --with scikit-learn python benchmarks/binary_ranking.py \
  --samples 100000 --distinct 32 --dtype float32 --layout strided --seed 42
cargo bench --locked -p evalrs-core --bench binary_ranking -- \
  100000 32 4 8192 7 42 random
```

The Python driver checks ROC AUC and average precision against a NumPy
tie-group reduction before timing. It reports one-shot scoring on ready
arrays, separate metric calls, streaming through final scoring, validated
append, repeated scoring on populated state, and merge of prepared shards.
Strided runs also measure explicit contiguous packing followed by scoring.
Use `--lists` to measure list conversion separately and with scoring. Each
JSONL result includes the timing samples and memory from a fresh process.

The Rust harness generates its own inputs and writes CSV timings. It measures
the native scoring, append, streaming and merge paths, plus two
sort-only diagnostics. Use `--help` for the positional argument order.

## Categorical probability

After the release setup above, run a binary workload and a wide multiclass
workload. The Python comparator uses scikit-learn 1.7 or later for multiclass
Brier loss.

```sh
uv run --no-sync --with 'scikit-learn>=1.7' python benchmarks/probability.py \
  --samples 100000 --classes 2 --batch-size 8192 --dtype float32 --seed 42
uv run --no-sync --with 'scikit-learn>=1.7' python benchmarks/probability.py \
  --samples 4096 --classes 512 --batch-size 128 --layout fortran --seed 42
cargo bench --locked -p evalrs-core --bench probability -- \
  4096 512 128 7 42
```

The Python driver checks log loss, Brier score, top-k accuracy and ECE against
an independent NumPy reduction before timing. The scikit-learn comparison uses
NumPy for ECE and binary top-k. Ready-input calls include binding and validation.
Streaming includes fresh state, updates and final scoring on prepared batches.
Packing and list conversion have separate timings. The two direct-rank NumPy
cases show the cost with and without matching input checks. Each JSONL result
includes timing samples and fresh-process memory measurements unless
`--skip-memory` is set.

Use `--profile one` for log loss alone, or `--profile validation` for top-k with
`k` equal to the full class count. The latter exercises input validation without
a ranking pass. Use `--distribution boundary` to generate rows near the
configured normalization tolerance. The native harness writes CSV timings
for one-shot, update, streaming, finalization and merge without Python setup.

## Scalar regression

After the release setup above, run an unweighted workload and a weighted
workload with strided inputs from the repository root.

```sh
uv run --no-sync --with scikit-learn --with scipy python benchmarks/regression_expansion.py \
  --samples 100000 --batch-size 8192 --profile all --seed 42
uv run --no-sync --with scikit-learn --with scipy python benchmarks/regression_expansion.py \
  --samples 100000 --batch-size 8192 --profile all --weights sparse \
  --dtype float32 --weight-dtype float32 --layout strided --seed 42
cargo bench --locked -p evalrs-core --bench regression -- 100000 8192 7 all 42
```

The Python driver checks one-shot and streaming scores against NumPy before
timing. It compares trusted and validated NumPy reductions and independent
scikit-learn and SciPy calls where available. Input generation is outside
the timed calls. Ready-input calls include binding and validation. Streaming
includes new state, updates on prepared batches, and final scoring. Select
`--case` to measure packing, update, scoring on populated state, or merge
separately. Use `--memory` to include peak process memory from a fresh
subprocess. The driver writes JSONL with the workload and timing samples.

The Rust harness writes CSV for weighted and unweighted one-shot evaluation,
update, streaming, finalization and merge. The `all` profile also reports
isolated residual-reduction diagnostics.

For the full regression sweep, use the same release setup and pass a new
output directory. The sweep writes one JSONL file per workload. It covers
small and large batches, metric profiles, mixed-width vectors, strided input,
and several weight distributions.

```sh
uv run --no-sync --with scikit-learn --with scipy bash \
  benchmarks/run_regression_expansion.sh target/regression-sweep
```

Set `BENCHMARK_CPU` to an allowed logical CPU to pin the sweep on Linux.
Set `BENCHMARK_PYTHON` to use a specific benchmark interpreter. Arguments
after the output directory are forwarded to the Python driver, for example
`--repeats 2` for a shorter verification run.

## Minimal Rust study

The stand-alone comparison harness measures trusted Rust kernels alongside
the production core and ready-input Python baselines across six domains.
The study records numerical agreement before timing and describes the
different validation and accumulation guarantees.
[Methodology, selected results, and reproduction commands](minimal_rust/README.md)
