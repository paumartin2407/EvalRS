# Sparse multilabel benchmark

This benchmark exercises the native multilabel binding with all six metrics. Follow the [shared methodology](README.md) to create a release environment with NumPy, SciPy, and scikit-learn. The benchmark dependencies are installed separately from EvalRS.

## Workloads and reference checks

The seeded generator builds flat, sorted class indices and row offsets for both sides. Each row draws two Poisson sizes, capped at half the configured classes, and independently forces a fraction of pairs to be empty. It samples a binomial number of shared labels from the smaller row size and draws the additional predictions outside the reference set. The imbalanced generator directs 80% of class draws to the first 10% of classes before rejecting duplicates. Measured overlap is global Jaccard, the total intersections divided by total unions. It can differ from the input overlap parameter and from sample-averaged Jaccard.

The independent oracle uses Python sets and class counters for all six metrics. On every workload it checks EvalRS one-shot and streaming in both input layouts, scikit-learn on CSR indicator matrices, and a fused NumPy/SciPy implementation on the same CSR matrices. The bounded compatibility workload also checks scikit-learn against dense indicators. With the measured scikit-learn version, all six metrics accept CSR, including sample Jaccard and F1. Scikit-learn receives references first, every configured indicator column for macro F1, and `zero_division=0` for Jaccard and F1. Those options give zero sample Jaccard and F1 for empty pairs, while subset accuracy counts such a pair as a match. The agreement gate uses `rtol=1e-10` and `atol=1e-12`.

| Preset | Rows | Classes | Distribution | Target active labels | Overlap setting | Observed prediction / reference labels per row | Global Jaccard | Both-empty rows | Streaming batch |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `compatibility` | 1,000 | 100 | Uniform | 4 | 0.6 | 3.591 / 3.614 | 0.2809 | 96 | 128 |
| `imbalanced` | 20,000 | 1,000 | Imbalanced | 6 | 0.5 | 5.412 / 5.418 | 0.2380 | 1,990 | 1,024 |
| `wide` | 10,000 | 200,000 | Uniform | 4 | 0.7 | 3.615 / 3.628 | 0.3329 | 948 | 512 |

All runs used seed 42 and a forced empty-pair probability of 0.1. The dense comparison is limited to 2 million indicator cells per side.

## Timing boundaries

- **Nested preparation** materializes two Python list-of-list inputs from existing index and offset arrays. **CSR preparation** constructs two SciPy CSR indicators and allocates their unit-valued data arrays. SciPy may share compatible index buffers. **Dense preparation** allocates two dense indicators and scatters active labels.
- **Flat preparation** converts the index and offset arrays to four Python lists. The batch variants prepare all batches in memory before returning. Flat batch preparation rebases each batch's offsets to start at zero.
- **Ready EvalRS one-shot** starts with the nested or flat inputs ready and includes Python binding, label conversion, accumulator construction, validation, counting, scoring, and result creation. **Ready EvalRS streaming** includes creating the evaluator, all updates, and final scoring. Batch slicing occurs before timing.
- **EvalRS end to end** starts with the same canonical flat arrays for both layouts. It includes building the nested or flat Python sequences and running the evaluator. Streaming prepares all batches and then evaluates them. The elapsed time is measured directly.
- **Scikit-learn** starts with ready CSR or dense indicators and uses six score calls, with the configured class labels ready before timing.
- **Fused CSR** assumes ready binary CSR matrices with the same shape, unique indices, and no explicitly stored zeros. It computes a single sparse intersection, derives row sizes from offsets and class supports from indices, and scores all six metrics. The timing excludes packing and validating the CSR assumptions. EvalRS ready-input timing still includes extraction and validation of Python sequences.
- **Row-conversion probe** uses the actual binding sequence extraction for both inputs on an isolated wheel build. It allocates and drops the Rust row vectors and includes the Python call. The streaming probe invokes it once per prebuilt batch. These timings isolate extraction by excluding evaluator construction, validation in the Rust core, counting, merging, and metric calculation. The separate timing medians do not form an exact stage decomposition.
- The timer excludes data generation, agreement checks, and destruction of the returned preparation or evaluation result. Each memory result is a fresh process's absolute peak RSS and includes imports, generation, and the scenario's own preparation. On this Linux host the worker reads `VmHWM` from `/proc/self/status` and reports MiB. On macOS the script uses `ru_maxrss` converted from bytes.

## Reproduction

Run from the project root after preparing the release benchmark environment. Set `bench_python` to the absolute path of that environment's Python interpreter. On the measured Linux host the runs were pinned to logical CPU 6.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for preset in compatibility imbalanced wide; do
  taskset -c 6 "$bench_python" benchmarks/multilabel.py --preset "$preset" --warmups 2 --repeats 7
done
```

The measured host used an AMD Ryzen AI 7 350 on x86-64 Linux 7.0.0-48 with glibc 2.43, CPython 3.13.18, rustc 1.101.0, EvalRS 0.1.0, NumPy 2.5.5, SciPy 1.18.1, and scikit-learn 1.10.0.

### Optional conversion-only probe

Use an isolated copy with the same Rust toolchain as the release build. Set `maturin_bin` to the absolute path of the project's Maturin executable and retain the same `bench_python` and thread settings. The added function is exclusive to the disposable wheel.

```sh
probe=$(mktemp -d)
cp -r Cargo.toml Cargo.lock README.md crates python pyproject.toml "$probe/"
"$bench_python" - "$probe" <<'PY'
from pathlib import Path
import sys

binding = Path(sys.argv[1]) / "crates/evalrs-python/src/multilabel.rs"
source = binding.read_text()
registration = "    module.add_class::<MultilabelEvaluator>()?;"
assert source.count(registration) == 1
binding.write_text(source.replace(
    registration,
    "    module.add_function(wrap_pyfunction!(_benchmark_multilabel_row_conversion, module)?)?;\n"
    + registration,
) + """
#[pyfunction]
fn _benchmark_multilabel_row_conversion(
    predictions: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let predictions = sequence::map_items(predictions, |row| sequence::labels(&row))?;
    let references = sequence::map_items(references, |row| sequence::labels(&row))?;
    drop(std::hint::black_box((predictions, references)));
    Ok(())
}
""")
PY
(
  cd "$probe"
  "$maturin_bin" build --release --locked --compatibility linux --out "$probe/wheel" -i "$bench_python"
)
"$bench_python" -m zipfile -e "$probe/wheel/"evalrs-*.whl "$probe/probe-install"
for preset in compatibility imbalanced wide; do
  PYTHONPATH="$probe/probe-install" taskset -c 6 "$bench_python" benchmarks/multilabel.py \
    --preset "$preset" --warmups 2 --repeats 7 \
    --scenario row-conversion-probe --scenario row-conversion-probe-streaming
done
```

## Release results

Each timing used two warmups and seven repeats. The peak columns are absolute RSS from a fresh worker per scenario. The conversion-only probe ran from a separate instrumented wheel; the other rows used the release wheel with the flat input adapter.

### Compatibility

| Scenario | Mode | Batch | Median ms | Samples/s | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| `nested-preparation` | conversion | - | 0.138 | 7,267,495 | 112.3 |
| `csr-preparation` | conversion | - | 0.015 | 67,948,631 | 112.2 |
| `dense-preparation` | conversion | - | 0.028 | 35,762,821 | 112.6 |
| `evalrs-one-shot` | one-shot | - | 0.115 | 8,714,977 | 112.5 |
| `evalrs-streaming` | streaming | 128 | 0.114 | 8,752,352 | 112.4 |
| `sklearn-csr` | one-shot | - | 2.736 | 365,461 | 113.0 |
| `sklearn-dense` | one-shot | - | 13.059 | 76,573 | 113.6 |
| `flat-preparation` | conversion | - | 0.024 | 42,527,856 | 112.0 |
| `nested-batch-preparation` | conversion | 128 | 0.107 | 9,312,548 | 112.2 |
| `flat-batch-preparation` | conversion | 128 | 0.036 | 27,717,723 | 112.0 |
| `evalrs-flat-one-shot` | one-shot | - | 0.047 | 21,093,041 | 112.5 |
| `evalrs-flat-streaming` | streaming | 128 | 0.054 | 18,538,430 | 112.3 |
| `evalrs-nested-e2e-one-shot` | one-shot | - | 0.249 | 4,021,442 | 112.3 |
| `evalrs-nested-e2e-streaming` | streaming | 128 | 0.243 | 4,116,649 | 112.6 |
| `evalrs-flat-e2e-one-shot` | one-shot | - | 0.080 | 12,478,163 | 112.5 |
| `evalrs-flat-e2e-streaming` | streaming | 128 | 0.099 | 10,137,361 | 112.4 |
| `row-conversion-probe` | conversion | - | 0.107 | 9,314,369 | 111.9 |
| `row-conversion-probe-streaming` | conversion | 128 | 0.101 | 9,934,531 | 112.3 |

### Imbalanced

| Scenario | Mode | Batch | Median ms | Samples/s | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| `nested-preparation` | conversion | - | 6.614 | 3,023,705 | 121.9 |
| `csr-preparation` | conversion | - | 0.023 | 852,369,587 | 118.4 |
| `evalrs-one-shot` | one-shot | - | 3.548 | 5,636,864 | 123.4 |
| `evalrs-streaming` | streaming | 1,024 | 3.581 | 5,584,898 | 121.7 |
| `sklearn-csr` | one-shot | - | 16.518 | 1,210,815 | 119.0 |
| `flat-preparation` | conversion | - | 0.997 | 20,050,266 | 117.8 |
| `nested-batch-preparation` | conversion | 1,024 | 6.964 | 2,871,773 | 120.8 |
| `flat-batch-preparation` | conversion | 1,024 | 1.051 | 19,020,718 | 118.8 |
| `evalrs-flat-one-shot` | one-shot | - | 2.025 | 9,877,460 | 120.2 |
| `evalrs-flat-streaming` | streaming | 1,024 | 1.810 | 11,049,791 | 118.2 |
| `evalrs-nested-e2e-one-shot` | one-shot | - | 11.818 | 1,692,338 | 123.0 |
| `evalrs-nested-e2e-streaming` | streaming | 1,024 | 11.469 | 1,743,760 | 121.3 |
| `evalrs-flat-e2e-one-shot` | one-shot | - | 3.644 | 5,488,818 | 119.8 |
| `evalrs-flat-e2e-streaming` | streaming | 1,024 | 3.388 | 5,903,078 | 119.0 |
| `row-conversion-probe` | conversion | - | 3.347 | 5,974,977 | 123.1 |
| `row-conversion-probe-streaming` | conversion | 1,024 | 3.187 | 6,275,213 | 121.6 |

### Wide

| Scenario | Mode | Batch | Median ms | Samples/s | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| `nested-preparation` | conversion | - | 2.398 | 4,169,857 | 117.6 |
| `csr-preparation` | conversion | - | 0.018 | 549,028,220 | 116.2 |
| `evalrs-one-shot` | one-shot | - | 2.932 | 3,410,413 | 130.4 |
| `evalrs-streaming` | streaming | 512 | 6.777 | 1,475,521 | 130.0 |
| `sklearn-csr` | one-shot | - | 380.294 | 26,295 | 137.2 |
| `flat-preparation` | conversion | - | 0.395 | 25,309,279 | 116.2 |
| `nested-batch-preparation` | conversion | 512 | 2.596 | 3,851,791 | 118.1 |
| `flat-batch-preparation` | conversion | 512 | 0.447 | 22,392,505 | 116.2 |
| `evalrs-flat-one-shot` | one-shot | - | 1.926 | 5,192,062 | 129.2 |
| `evalrs-flat-streaming` | streaming | 512 | 6.117 | 1,634,805 | 128.4 |
| `evalrs-nested-e2e-one-shot` | one-shot | - | 6.590 | 1,517,519 | 130.8 |
| `evalrs-nested-e2e-streaming` | streaming | 512 | 9.745 | 1,026,171 | 130.2 |
| `evalrs-flat-e2e-one-shot` | one-shot | - | 2.880 | 3,472,128 | 129.0 |
| `evalrs-flat-e2e-streaming` | streaming | 512 | 6.438 | 1,553,166 | 128.1 |
| `row-conversion-probe` | conversion | - | 1.099 | 9,102,925 | 118.3 |
| `row-conversion-probe-streaming` | conversion | 512 | 1.167 | 8,569,737 | 117.7 |

## Layout decision and API handoff

Ship the flat index-and-offset input. The imbalanced probe measured 3.347 ms for binding-side conversion of ready nested rows and 3.187 ms across ready nested batches. Those results identified a worthwhile conversion cost to target. In the paired release run on the same flat source, one-shot time including preparation fell from 11.818 ms with nested rows to 3.644 ms with flat inputs. Streaming fell from 11.469 ms to 3.388 ms. The wide preset improved from 6.590 ms to 2.880 ms one-shot and from 9.745 ms to 6.438 ms streaming. These comparisons apply to the measured flat data producers. Some streaming cost remains at high class counts, where each update initializes and merges class-sized state.

Use `evalrs._native.evaluate_multilabel_sparse(prediction_indices, prediction_offsets, reference_indices, reference_offsets, metrics, *, num_classes)` for one-shot evaluation, or `MultilabelEvaluator.update_sparse` with the four layout inputs. The binding converts lists and tuples of Python integers. The core validates offsets and passes borrowed rows to the same counting algorithm as the nested API. Streamed batches use offsets local to the batch. Both layouts can update the same evaluator or supply a shard to merge. The adapter's input contract covers explicit integer sequences. SciPy CSR and NumPy arrays serve as benchmark source or reference layouts. Task 07 should include the new export, method, and sequence types in public API and wheel verification. [Metric contract](../docs/metric_semantics.md)
