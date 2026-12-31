#!/usr/bin/env bash
# Run the regression matrix against the release extension in the selected Python environment.
set -euo pipefail

out="${1:?provide a new output directory}"
shift
runner="$(cd "$(dirname "$0")" && pwd)/regression_expansion.py"
python="${BENCHMARK_PYTHON:-python}"
if [[ -n "${BENCHMARK_CANDIDATE_PACKAGE:-}" ]]; then
    export PYTHONPATH="$BENCHMARK_CANDIDATE_PACKAGE${PYTHONPATH:+:$PYTHONPATH}"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export EVALRS_PARALLEL_MIN_SAMPLES=0 EVALRS_MULTILABEL_MIN_ROWS=0

pinned=()
if [[ -n "${BENCHMARK_CPU:-}" ]]; then
    pinned=(taskset -c "$BENCHMARK_CPU")
fi
pinned+=("$python" "$runner" "$@")
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"

for n in 7 255 256 257 1000 10000; do
    "${pinned[@]}" --samples "$n" --batch-size 257 --case ready --case streaming \
        --case validated > "$out/size-$n.jsonl"
done
for profile in max_error mape pearson variance absolute all; do
    "${pinned[@]}" --profile "$profile" > "$out/profile-$profile.jsonl"
done
for weights in uniform random sparse imbalanced; do
    "${pinned[@]}" --profile all --weights "$weights" --weight-dtype float32 \
        > "$out/weighted-$weights.jsonl"
done
"${pinned[@]}" --samples 1000000 --dtype float32 --reference-dtype float64 \
    --distribution offset --batch-size 8192 --case ready --case streaming \
    --case validated > "$out/mixed-offset.jsonl"
"${pinned[@]}" --samples 2000000 --dtype float32 --weights random --weight-dtype float32 \
    --case ready --case streaming --case numpy --case validated --case independent --memory \
    > "$out/weighted-f32-memory.jsonl"
"${pinned[@]}" --samples 2000000 --dtype float32 --case ready --case streaming \
    --case numpy --case validated --case independent --memory > "$out/unweighted-f32-memory.jsonl"
"${pinned[@]}" --samples 250000 --layout strided --weights sparse \
    --distribution near-zero --batch-size 256 --case ready --case streaming \
    --case pack --case packed --case validated > "$out/strided-sparse-near-zero.jsonl"
"${pinned[@]}" --samples 10000 --distribution large-residual --weights imbalanced \
    --batch-size 47 --case ready --case streaming --case update --case compute --case merge \
    --case validated > "$out/imbalanced-large-residual.jsonl"
