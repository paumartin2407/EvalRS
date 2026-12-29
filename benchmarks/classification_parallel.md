# Experimental Rayon multiclass benchmark

Task 08 measured 2.172 ms for EvalRS and 6.798 ms for fused NumPy on the ready-int32, all-ten, 1M-sample one-shot workload. Native validation and counting accounted for over 99.6% of the measured large-workload stage totals, including sharded streaming. That justified testing parallel counting. The accuracy-only NumPy match count remains a separate baseline because it does less work. Task D's flat multilabel input improved the imbalanced one-shot path including preparation from 11.818 ms to 3.644 ms, and the wide workload still incurred class-sized streaming costs. This experiment targets multiclass. See the original [multiclass results](README.md) and [multilabel results](multilabel.md).

## Runtime controls

The standard build includes Rayon. Set `EVALRS_PARALLEL_MIN_SAMPLES` to a positive sample count before starting the process. The setting is read on the first update. An unset, zero, or invalid value selects sequential counting. The threshold is evaluated per update, so a short final batch can fall back to sequential counting.

EvalRS creates a dedicated Rayon pool on the first eligible update. Set `RAYON_NUM_THREADS` to control its size. When the Rayon thread settings are unset, the pool uses the process's available logical parallelism. A one-thread pool, pool initialization failure, or capacity for fewer than two chunks selects sequential counting. Each update creates at most one partial accumulator per pool thread and caps the partial count arrays at 8 MiB per update. Scratch count storage is bounded by `24 × classes × chunks` bytes, plus vector metadata and pool memory. At eight chunks and 1,000 classes, the count arrays use at most 187.5 KiB. Concurrent Rust callers each have their own bounded update scratch.

Each chunk runs the existing label validation and counting code. Worker errors leave the destination untouched and use indices relative to the original batch. The caller waits for workers to finish before merging successful partials. The Python binding retains the GIL and the existing buffer guards throughout the native call. Rayon receives only Rust slices. The existing requirement to prevent concurrent mutation through aliases still applies.

## Measurement method

The measured machine was an AMD Ryzen AI 7 350 on x86-64 Linux, with affinity restricted to logical CPUs 0–7, one per physical core. The binaries used rustc 1.101.0, EvalRS 0.1.0, and Rayon 1.12.0. Python used CPython 3.13.18, NumPy 2.5.5, SciPy 1.18.1, and scikit-learn 1.10.0, with numerical libraries limited to one thread. All timed rows used the imbalanced generator, seed 42, all ten metrics, three warmups, and 11 repeats in a fresh process for each configuration.

In the native harness, the counting stage includes validation, worker dispatch, scratch allocation, and reduction when the parallel path runs. It excludes evaluator construction, plan parsing, final metric calculation, and input generation. The harness checks counts against an independent count and checks workflow scores. Python times the complete API call on ready contiguous int32 arrays, including a fresh evaluator, every update in the streaming case, and final scoring. Batch views are prepared before timing. Python checks scores against fused NumPy with the shared benchmark tolerances. The Rust and Python generators are independently seeded.

The forced sweep used a minimum of 1 to expose dispatch cost on small batches. At one thread the update uses the sequential loop. An explicit disabled control used a minimum of 0. The guarded run used a minimum of 65,536 as an exploratory cutoff. Timing excludes lazy pool construction through untimed warmups. Python peak RSS uses a separate fresh process that includes imports, workload generation, input setup, and the first call. Native peak RSS includes prebuilt labels, reference counts, checks, pool startup, warmups, and repeats. Input generation can dominate Python high-water marks.

## Reproduction

Prepare the Rust and Python benchmark environments using the [release setup](README.md#release-setup), then rebuild the editable extension. The original measurements used the then-optional Rayon feature.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-sync maturin develop --release --locked
```

For the 10M one-shot case, run these commands. On other machines, use the same available physical cores for all rows, adapting or omitting the Linux affinity command. To reproduce the streaming sweep, use `streaming` for the workflow and mode and substitute the batch sizes in the results. Use `--samples 1000000 --classes 100` for the 1M cases and `--samples 1000 --classes 10` for the small one-shot case. Repeat the loop in fresh processes to assess run-to-run spread. Set the minimum to 0 or 65536 with four threads for the disabled and guarded runs.

```sh
export EVALRS_PARALLEL_MIN_SAMPLES=1
for threads in 1 2 4 8; do
  export RAYON_NUM_THREADS="$threads"
  taskset -c 0-7 cargo bench -p evalrs-core --bench classification \
    --locked -- --workflow one-shot \
    --samples 10000000 --classes 1000 --batch-size 131072 \
    --distribution imbalanced --seed 42 --profile all --warmups 3 --repeats 11
  uv run --no-sync --with scikit-learn --with scipy taskset -c 0-7 \
    python benchmarks/classification_parallel.py --mode one-shot \
    --samples 10000000 --classes 1000 --batch-size 131072 \
    --distribution imbalanced --seed 42 --warmups 3 --repeats 11
done
```

## Results

Each cell reports **native counting ms / complete Python API ms**. Values for both large one-shot workloads, 1M streaming at 16,384, 65,536, and 131,072, and 10M streaming at 131,072 are medians of three independent process medians. Other rows are from one process per configuration. All score checks passed.

| Samples | Classes | Mode | Batch | 1 thread | 2 threads | 4 threads | 8 threads |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 100 | one-shot | — | 2.199 / 2.177 | 2.837 / 1.183 | 1.523 / 1.576 | 0.957 / 0.846 |
| 10,000,000 | 1,000 | one-shot | — | 21.957 / 22.054 | 14.078 / 13.967 | 6.458 / 6.958 | 7.956 / 7.848 |
| 1,000,000 | 100 | streaming | 128 | 2.383 / 3.821 | 35.528 / 29.384 | 41.269 / 47.274 | 41.526 / 44.844 |
| 1,000,000 | 100 | streaming | 1,024 | 2.217 / 2.447 | 5.159 / 5.853 | 5.725 / 6.764 | 5.938 / 6.278 |
| 1,000,000 | 100 | streaming | 4,096 | 2.209 / 2.268 | 2.187 / 2.281 | 3.236 / 3.471 | 2.413 / 2.254 |
| 1,000,000 | 100 | streaming | 16,384 | 2.223 / 2.226 | 1.381 / 1.475 | 1.757 / 1.828 | 1.251 / 1.487 |
| 1,000,000 | 100 | streaming | 65,536 | 2.246 / 2.278 | 1.263 / 3.130 | 1.639 / 1.627 | 0.922 / 0.917 |
| 1,000,000 | 100 | streaming | 131,072 | 2.222 / 2.262 | 1.234 / 1.251 | 1.733 / 1.621 | 0.866 / 0.920 |
| 1,000,000 | 100 | streaming | 262,144 | 2.273 / 2.248 | 1.336 / 1.264 | 1.684 / 1.672 | 0.911 / 0.841 |
| 10,000,000 | 1,000 | streaming | 131,072 | 23.763 / 23.528 | 15.091 / 15.564 | 10.361 / 15.023 | 10.252 / 10.251 |
| 1,000 | 10 | one-shot | — | 0.0065 / 0.0028 | 0.0096 / 0.0092 | 0.0099 / 0.0088 | 0.022 / 0.040 |

For 1M one-shot, Python reached **2.57×** the one-thread throughput with eight threads. Across the three processes, the eight-thread medians ranged from 0.830 to 0.880 ms and one-thread medians ranged from 2.175 to 3.342 ms. For 10M one-shot, the four-thread median improved Python latency **3.17×**. Four-thread medians ranged from 6.081 to 11.182 ms, and eight-thread medians ranged from 7.831 to 8.058 ms. Four threads had the best median. Eight threads had the tighter observed range and the best 10M streaming median. The four-thread Python medians at 10M streaming ranged from 11.336 to 17.736 ms.

Forced parallelism regressed at 128 and 1,024 samples per update. At 4,096 the fastest Python result was within 1% of sequential and four threads were slower. At 16,384 all three parallel configurations improved the median on the 100-class workload, with four-thread medians ranging from 1.042 to 2.024 ms. That brackets the observed crossover between roughly 4K and 16K on this workload. At 65,536 and 131,072, four and eight threads beat sequential in each of the three process runs. Two threads at 65,536 had lower native counting time but higher Python median latency, with substantial run-to-run variation.

### Throughput and process memory

Cells report **Python million samples/s / native peak RSS MiB / Python peak RSS MiB**. Throughput uses the Python latency above. RSS values use the same process grouping and are absolute peaks.

| Workload | 1 thread | 2 threads | 4 threads | 8 threads |
| --- | ---: | ---: | ---: | ---: |
| 1K one-shot | 354.0 / 2.68 / 111.22 | 109.1 / 2.73 / 111.48 | 113.7 / 2.73 / 111.66 | 25.2 / 2.84 / 111.39 |
| 1M one-shot | 459.4 / 10.30 / 127.54 | 845.3 / 10.33 / 127.35 | 634.3 / 10.40 / 127.75 | 1182.6 / 10.50 / 127.75 |
| 10M one-shot | 453.4 / 79.02 / 272.78 | 716.0 / 79.10 / 273.26 | 1437.2 / 79.18 / 272.78 | 1274.2 / 79.36 / 272.98 |
| 1M streaming, batch 128 | 261.7 / 10.29 / 129.24 | 34.0 / 10.39 / 129.46 | 21.2 / 10.43 / 129.71 | 22.3 / 10.63 / 129.69 |
| 1M streaming, batch 65,536 | 438.9 / 10.34 / 127.55 | 319.4 / 10.38 / 127.80 | 614.6 / 10.43 / 127.80 | 1090.8 / 10.54 / 127.59 |
| 10M streaming, batch 131,072 | 425.0 / 79.00 / 273.12 | 642.5 / 79.11 / 273.17 | 665.6 / 79.21 / 273.15 | 975.5 / 79.54 / 273.23 |

The four-thread 10M one-shot native peak rose by about 0.16 MiB. Python high-water marks moved by less than 1 MiB across thread configurations on the two one-shot workloads. These process-level peaks include workload setup and can hide small allocation differences.

### Four threads with a minimum batch size

Each timing is from one fresh process per setting. The tested threshold of 65,536 bypassed dispatch for the small streaming batches, while larger batches retained an improvement even with a short tail handled sequentially.

| Workload | Disabled native / Python ms | Minimum 65,536 native / Python ms |
| --- | ---: | ---: |
| 1M one-shot | 2.177 / 2.219 | 1.532 / 1.589 |
| 10M one-shot | 22.785 / 22.554 | 10.665 / 13.983 |
| 1M streaming, batch 128 | 2.374 / 3.798 | 2.379 / 3.855 |
| 1M streaming, batch 1,024 | 2.233 / 2.495 | 2.232 / 2.452 |
| 1M streaming, batch 16,384 | 2.195 / 2.251 | 2.192 / 2.249 |
| 1M streaming, batch 65,536 | 2.227 / 2.182 | 1.625 / 1.727 |
| 10M streaming, batch 131,072 | 23.366 / 24.032 | 8.455 / 12.595 |

## Engine decision

Keep the prototype opt-in. Four threads and a 65,536-sample minimum are a conservative starting configuration for further experiments on this host. The 1M and 10M workloads favored different thread counts, and the measurements cover one CPU, one label distribution, and contiguous int32 inputs. The measured crossover supports a sequential fallback. A production default would need evidence across class counts, label distributions, input dtypes, and concurrent workloads, including first-call pool startup.
