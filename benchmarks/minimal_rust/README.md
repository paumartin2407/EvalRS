# Minimal Rust benchmark study

Minimal Rust is a benchmark-only comparator for single-label and sparse
multilabel classification, unweighted and weighted regression, categorical
probabilities, and binary ranking. It builds as a standalone native harness
and a separate Python extension. The production wheel needs no changes to
run the comparison.

## What is timed

Both native implementations receive the same prepared inputs. Plan
construction is outside native timing. Ready-input Python timings include
binding, plan construction, and scoring. One-shot profiles cover individual
metrics, all metrics in separate calls, all metrics fused in one call, and
selected metric groups. Production streaming is measured separately.

The comparator assumes trusted inputs and omits semantic validation, checked
arithmetic, compensated reductions, and reusable transactional state. The
Python adapter still checks the array layout and types. Timing differences
therefore cover differences in work and numerical guarantees as well as
implementation choices. Each result must agree with the reference within
the workload's tolerance before it receives a timing. Missing paths and
score disagreements are recorded without a latency.

## Selected results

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

## Reproduce the study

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
  --warmups 3 --repeats 7 --workload small --workload compatibility --workload wide \
  --workload binary-small --workload wide-f32 --workload ties --workload legacy-small \
  --workload expanded-size-1000 --workload signed-cancellation-limit --workload weighted-sparse
"$BENCHMARK_PYTHON" benchmarks/minimal_rust/summarize.py "$study/selected"
```

Set `BENCHMARK_CPU` to an allowed logical CPU before running the measurements
to pin the process. Omit the `--workload` selectors for the full matrix. The
output includes environment and artifact identities, workload configurations,
numerical agreement, and raw timing samples. The summarizer writes
`comparisons.csv`, `fusion.csv`, and `summary.json`.
