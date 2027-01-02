# Minimal Rust benchmark study

Minimal Rust is a benchmark-only comparator for single-label and sparse
multilabel classification, unweighted and weighted regression, categorical
probabilities, and binary ranking. It builds as a standalone native harness
and a separate Python extension. The production wheel needs no changes to
run the comparison.

## What is timed

Both native implementations receive the same prepared inputs. Plan
construction is outside native timing. The EvalRS and Minimal Rust Python timings include
binding, plan construction, and scoring. One-shot profiles cover individual
metrics, all metrics in separate calls, all metrics fused in one call, and
selected metric groups. Production streaming is measured separately.

The comparator mirrors the regression reduction and block choices, uses
exact integer agreement and tie counts, and selects dense or sparse row
markers for multilabel classification. It uses a separate rank pass on
wide probability rows. It assumes trusted inputs and omits semantic validation, checked
arithmetic, compensated reductions, and reusable transactional state. The
Python adapter still checks the array layout and types. Timing differences
therefore cover differences in work and numerical guarantees as well as
implementation choices. Each result must agree with the reference within
the workload's tolerance before it receives a timing. Missing paths and
score disagreements are recorded without a latency.

## Regression optimization results

The paired native rerun used clean production builds from `5811801` and
`b9b7599`. Both ran the same comparison harness and represented inputs.
Each workload has 250,000 rows. The order was baseline, candidate, candidate,
baseline. Each run used three warmups and seven timing samples. The table
reports the median of the two per-run medians for each build. Measurements
used one logical CPU on an AMD Ryzen AI 7 350 under Linux, Rust 1.101.0,
CPython 3.13.18, NumPy 2.5.5, SciPy 1.18.1, and scikit-learn 1.10.0.

| Workload | Metric profile | Before | After | Speedup |
| --- | --- | ---: | ---: | ---: |
| `legacy-f64` | `max_error` | 753.08 µs | 195.24 µs | 3.86× |
| `legacy-f64` | `mse` and `rmse` | 395.21 µs | 252.16 µs | 1.57× |
| `legacy-f64` | `r2` and `explained_variance` | 1,386.74 µs | 590.42 µs | 2.35× |
| `legacy-f64` | All nine, fused | 1,655.88 µs | 1,657.79 µs | 1.00× |
| `weighted-random` | `pearson` | 3,120.09 µs | 1,657.05 µs | 1.88× |
| `weighted-random` | All nine, fused | 4,084.60 µs | 2,848.54 µs | 1.43× |

The candidate harness also replayed eight workloads across all six domains.
It recorded 603 checked timings, 53 unavailable comparisons, and 18 score
mismatches. All mismatches came from `signed-cancellation-limit`, where
Minimal Rust and some NumPy-based comparators disagreed with the signed
error oracle. EvalRS matched the oracle. The wide probability comparison
uses a split rank pass in Minimal Rust and an inline rank pass in the
production build, so it measures the effect of different algorithms as
well as the validation and accumulation costs.

## Historical results before alignment

The production wheel and Rust library were built from a clean checkout of
`102b480`. The comparison harness was `034ab60`. The run used one logical
CPU on an AMD Ryzen AI 7 350 under Linux, Rust 1.101.0, CPython 3.13.18,
NumPy 2.5.5, SciPy 1.18.1, and scikit-learn 1.10.0. Rayon and numerical
libraries were limited to one thread. The table shows median native
latency for one fused call requesting all metrics in each workload,
after three warmups and seven measured repetitions.

| Domain | Workload | Rows | Minimal Rust | EvalRS core |
| --- | --- | ---: | ---: | ---: |
| Single-label classification | `small` | 1,000 | 0.731 µs | 1.163 µs |
| Sparse multilabel | `compatibility` | 1,000 | 13.695 µs | 9.708 µs |
| Sparse multilabel | `wide` | 10,000 | 723.019 µs | 2,897.326 µs |
| Regression | `expanded-size-1000` | 1,000 | 5.059 µs | 6.653 µs |
| Weighted regression | `weighted-sparse` | 250,000 | 365.908 µs | 1,197.811 µs |
| Categorical probability | `wide-f32` | 8,192 | 11,898.062 µs | 14,294.537 µs |
| Binary ranking | `ties` | 250,000 | 895.461 µs | 963.088 µs |

The selected run covered 11 workloads and recorded 838 checked timing rows
and 68 unavailable comparisons. All 18 numerical mismatches came from
the deliberately adversarial `signed-cancellation-limit` workload. EvalRS
matched the `math.fsum` reference for mean signed error. Minimal Rust and
some NumPy-based comparisons lost part of the signed sum, so those rows
have no reported latency. The other timings describe these workloads on
this host.

## Run the current benchmark

Use Linux with a standard GIL-enabled CPython, Rust with Clippy, and uv.
Run from the repository root. Start with a new study directory so the wheel,
diagnostic build, and output all belong to the same run.

```sh
uv sync --locked --no-install-project
uv pip install --python .venv/bin/python 'scikit-learn>=1.7' scipy
export BENCHMARK_PYTHON="$PWD/.venv/bin/python"
export PYO3_PYTHON="$BENCHMARK_PYTHON"
study="$PWD/target/minimal-rust-study"
export CARGO_TARGET_DIR="$study/production"

.venv/bin/maturin build --locked --release --compatibility linux \
  --interpreter "$BENCHMARK_PYTHON" --out "$study/wheels"
"$BENCHMARK_PYTHON" -m zipfile -e "$study"/wheels/evalrs-*.whl "$study/package"
cargo build --locked --release -p evalrs-core
benchmarks/minimal_rust/build.sh "$study/diagnostic" "$CARGO_TARGET_DIR"

benchmarks/minimal_rust/run.sh "$study/selected" "$study/package" "$study/diagnostic" \
  --warmups 3 --repeats 7 --workload small --workload compatibility --workload wide-f32 \
  --workload ties --workload legacy-small --workload signed-cancellation-limit \
  --workload weighted-sparse
"$BENCHMARK_PYTHON" benchmarks/minimal_rust/summarize.py "$study/selected"
```

Set `BENCHMARK_CPU` to an allowed logical CPU before running the measurements
to pin the process. Omit the `--workload` selectors for the full matrix. The
output includes environment and artifact identities, workload configurations,
numerical agreement, and raw timing samples. The summarizer writes
`comparisons.csv`, `fusion.csv`, and `summary.json`.

### Reproduce the paired regression comparison

Build a second wheel and core library from a worktree at `5811801`. Use a
separate target directory for each build. Extract the baseline and current
wheels into `$study/baseline/package` and `$study/candidate/package`.
From the current checkout, run `build.sh` against each target and put the
diagnostic outputs in the corresponding `diagnostic` directories.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 EVALRS_PARALLEL_MIN_SAMPLES=0 EVALRS_MULTILABEL_MIN_ROWS=0

for trial in baseline-1 candidate-1 candidate-2 baseline-2; do
  build="$study/${trial%-*}"
  PYTHONPATH="$build/diagnostic:$build/package" \
    taskset -c "${BENCHMARK_CPU:?set to an allowed logical CPU}" "$BENCHMARK_PYTHON" \
    benchmarks/minimal_rust/runner.py --native "$build/diagnostic/minimal-rust-native" \
    --output "$study/paired/$trial" --domain regression --domain weighted_regression \
    --workload legacy-f64 --workload weighted-random --warmups 3 --repeats 7
done
```

Compare rows with `implementation=evalrs_core` and `boundary=native_prepared`
in the four `measurements.jsonl` files. Group by workload and metric profile.
For each build, take the median of the two per-run medians.
