#!/usr/bin/env bash
# Run all six matched domains consecutively. Extra flags
# are forwarded to runner.py (for example --warmups, --repeats or --workload).
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
output="$(realpath -m "${1:?provide a new output directory}")"
package="$(realpath "${2:?provide an extracted production wheel}")"
build="$(realpath "${3:?provide the diagnostic build directory}")"
shift 3
python_bin="${BENCHMARK_PYTHON:-$root/.venv/bin/python}"
pinned=()
if [[ -n "${BENCHMARK_CPU:-}" ]]; then
    pinned=(taskset -c "$BENCHMARK_CPU")
fi
mkdir -p -- "$(dirname "$output")"
mkdir -- "$output"
export PYTHONPATH="$build:$package${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 EVALRS_PARALLEL_MIN_SAMPLES=0 EVALRS_MULTILABEL_MIN_ROWS=0

{
    date -u +%FT%TZ
    git rev-parse HEAD
    git status --porcelain --untracked-files=no
    rustc -Vv
    cargo -V
    uname -smr
    lscpu
    "${pinned[@]}" "$python_bin" - <<'PY'
import importlib.metadata
import os
import sys
import _minimal_rust
import evalrs

print("affinity", sorted(os.sched_getaffinity(0)))
print(sys.version)
print("evalrs", evalrs.__file__)
print("minimal_rust", _minimal_rust.__file__)
for name in ("numpy", "scipy", "scikit-learn"):
    print(name, importlib.metadata.version(name))
PY
    sha256sum "$build/minimal-rust-native" "$build/_minimal_rust.so" "$package"/evalrs/_native*.so
    sha256sum benchmarks/minimal_rust/{run.sh,runner.py,timing.py,*_cases.py,classification.rs,probability.rs,ranking.rs,regression.rs,native.rs,binding.rs,build.sh}
    sha256sum benchmarks/{binary_ranking,classification,multilabel,probability,regression_expansion,regression_expansion_references,sparse_optimizations}.py
    env | sort | awk -F= '/^(OPENBLAS_NUM_THREADS|OMP_NUM_THREADS|MKL_NUM_THREADS|BLIS_NUM_THREADS|RAYON_NUM_THREADS|EVALRS_PARALLEL_MIN_SAMPLES|EVALRS_MULTILABEL_MIN_ROWS|RUSTFLAGS|CARGO_ENCODED_RUSTFLAGS)=/'
    printf 'command:'
    printf ' %q' "$0" "$output" "$package" "$build" "$@"
    printf '\n'
} > "$output/environment.txt"

for domain in ranking probability regression weighted_regression classification multilabel; do
    "${pinned[@]}" "$python_bin" benchmarks/minimal_rust/runner.py \
        --native "$build/minimal-rust-native" --output "$output/$domain" \
        --domain "$domain" --memory "$@"
done
