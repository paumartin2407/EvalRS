# EvalRS threading campaign

This campaign measures binary, multiclass, and multilabel evaluation on one Linux host. The original campaign used two isolated release builds. The build compiled without Rayon supplied the sequential control. The standard build now includes Rayon and uses sequential execution when the runtime thresholds are unset or zero.

## Main matrix

The runner defines eight anchors. It runs each one-shot case once per thread configuration and crosses streaming batches smaller than the dataset with each thread configuration.

| Family | Anchors |
| --- | --- |
| Binary | 1M balanced samples and 10M imbalanced samples with high agreement |
| Multiclass | 1M samples with 100 classes and 10M samples with 1,000 classes |
| Multilabel | Compatibility, imbalanced, and 200K-class wide presets, plus a 250K-row workload |

The main grid includes the sequential control and 1, 2, 4, 8, and 16 configured Rayon threads where available. Streaming batches are 128, 1,024, 4,096, 8,192, 16,384, 32,768, 65,536, 131,072, and 262,144 rows or samples. The runner restricts ordinary cases to one logical CPU per physical core. It additionally runs sequential and eight-thread controls on the full logical mask, which is also used for 16 threads on the measured host.

Each primary point uses five fresh processes, with the first call recorded separately, three warmups, and eleven timed calls per process. Variations use three fresh processes. The runner selects nearby streaming sizes around the first batch with at least a 5% median Python improvement, comparing sequential and threaded timings for the same workload configuration and physical-core affinity. Full-logical-affinity observations remain in the output for separate comparisons. This is a rule for choosing follow-up cases. Confirmation uses two additional seeds and five processes per configuration. Dedicated cold and delayed-start cases use twenty fresh processes per setting.

## Variations and timing boundaries

- Single-label cases vary sample count between 1K and 10M, class count between 2 and 10,000, label skew, prediction agreement, input dtype and layout, and metric profile. The `one` profile requests accuracy and `cached` requests accuracy and weighted recall. Splitting uses samples and stays independent of class count.
- Multilabel cases vary row count up to 1M, class count up to 1M, active label density, label skew, row-length skew, overlap, and empty rows. The runner uses a 1 GiB planning budget for input and working storage per generated workload. Nested and flat Python paths are timed on ready inputs and including packing. The native harness uses the flat layout.
- Multilabel workers keep row pairs intact. They can balance by row count or by active labels plus a per-row cost. The experimental reduction either scans class arrays or visits only classes touched by each worker. Both versions use dense worker-local counters and row markers. Dense mode allows up to 128 MiB of estimated worker scratch per update. Touched mode includes its index list in the same cap. The effective number of chunks can be lower than the configured pool size.
- Native single-label one-shot timing calls `ClassificationPlan::evaluate_labels` with prebuilt inputs and a parsed plan. This exercises the production match-only path for the relevant profiles. The native one-shot total includes validation and scoring, and update-stage timings are blank. Native standalone operations based on the streaming accumulators also report time inside their update calls. Separate multilabel diagnostic calls report the sum of worker setup times, the sum of worker row-processing times, and reduction wall time. The worker sums can exceed wall time because workers overlap. Diagnostic runs are separate from steady-state measurements.
- Python timing reports the full evaluator call, with import and data preparation timed separately. Cold timing starts at the first timed call after imports and input setup, with lazy pool startup included when a batch is eligible. A delayed-start check first evaluates a small batch under a positive minimum. These are fresh process measurements with cached datasets.
- The concurrency phase runs synchronized independent Python processes and synchronized Rust callers under an eight-core budget on the measured host. The CSV estimates aggregate throughput from the longest timed call in each synchronized round, keeping launch and barrier overhead outside the call boundary. Native callers share the process's Rayon pool. Python processes each have their own pool.

Inputs are generated once per workload and seed and stored outside the timed regions. Single-label results are checked against fused NumPy. Multilabel results are checked against a Python set-and-counter oracle. Rust unit tests also verify raw counts and check that invalid or overflowing batches leave the accumulator intact. Linux peak RSS includes process setup. The runner records the high-water mark before evaluation, after the first call, and after warm calls.

## Build and run

Use the [benchmark Python environment](README.md#release-setup), including NumPy, SciPy, scikit-learn, and Maturin. Build the harness and note the executable path that Cargo prints.

```sh
cargo bench -p evalrs-core --bench threading --locked --no-run
maturin build --release --locked --compatibility linux --out target/threading-wheel
python -m zipfile -e target/threading-wheel/evalrs-*.whl target/threading-wheel-unpacked
```

Set `native_bench` to the harness executable path. Add `--pilot` for a short pass that includes both input families and the multiclass match-only path. Reusing the same output directory resumes from its observation checkpoint when the protocol, runner sources, native executable and unpacked wheel contents, dependency and toolchain provenance, environment, CPU affinity, and sampling settings agree. Use a new directory when any of those inputs change, including when moving from a pre-versioned campaign. The default control uses the same binary and wheel with the parallel thresholds set to zero. The optional `--native-sequential` and `--sequential-wheel` arguments support historical experiments. Archived single-label native harnesses measured a full-accumulator one-shot case. Use the same current binary and wheel for comparisons that require the production one-shot boundary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/threading_campaign.py \
  --native "$native_bench" --wheel target/threading-wheel-unpacked \
  --output target/threading-experiment/current-run

python benchmarks/threading_summary.py target/threading-experiment/current-run
```

The run directory contains the configuration manifest, raw observations with commands and environment settings, observed workload characteristics, selected crossover batches, and the current phase. Each observation carries a campaign fingerprint and a dataset fingerprint. Dataset manifests record generator provenance, configuration and seed, oracle scores, and the hashes of the arrays loaded by the workers. Array hashes are verified before reusing a dataset. The manifest records the Rust toolchain on `PATH` at run time, so preserve the original build command and compiler metadata when using prebuilt artifacts. The summary command produces CSV and Markdown from completed observations and can be run while a campaign is in progress.

## Sequential runtime check after consolidating the build

A follow-up compared the archived release compiled without Rayon against the standard release with Rayon present and both activation thresholds unset. Both builds used the same inputs from seed 42, all requested metrics, one pinned logical CPU, and one numerical-library thread. Each row used seven pairs of fresh processes, with the run order alternated within pairs. Each process used seven warmups and 31 timed calls. The table shows the median of paired percentage changes in warm latency. Positive values mean the current build was slower.

| Workload | Native end to end | Python API |
| --- | ---: | ---: |
| Binary, 1K samples, one-shot | +0.39% | +0.73% |
| Binary, 1M samples, one-shot | −0.20% | +2.66% |
| Binary, 1M samples, batches of 128 | +0.27% | +1.40% |
| Multiclass, 10M samples and 1,000 classes, one-shot | −0.56% | +2.16% |
| Multilabel, 20K rows and 1,000 classes, one-shot | +0.02% | +0.14% |
| Multilabel, 10K rows and 200K classes, one-shot | +0.72% | −3.52% |

Native differences stayed below 1% in these cases. Python results varied by workload, including a small slowdown for the large single-label calls. The comparison measures the net difference between these releases on this host. A fresh-process check on the current wheel confirmed that a sequential evaluation leaves the process at one thread and an eligible evaluation with a four-thread Rayon pool increases it to five.
