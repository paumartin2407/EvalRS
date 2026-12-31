#!/usr/bin/env bash
# Build the native harness and a separate diagnostic extension. The ordinary
# production wheel uses the original manifest and source without any overlays.
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
build="$(realpath -m "${1:?provide an empty/new diagnostic build directory}")"
production="$(realpath "${2:?provide a release cargo target containing evalrs-core}")"
export PYO3_PYTHON="${BENCHMARK_PYTHON:-$root/.venv/bin/python}"
export PYO3_BUILD_EXTENSION_MODULE=1

source_dir="$build/source/crates/evalrs-python"
mkdir -p "$source_dir/src"
cp Cargo.toml Cargo.lock "$build/source/"
ln -sfn "$root/crates/evalrs-core" "$build/source/crates/evalrs-core"
sed 's/^name = "_native"$/name = "_minimal_rust"/' crates/evalrs-python/Cargo.toml > "$source_dir/Cargo.toml"
ln -sf "$root/crates/evalrs-python/build.rs" "$source_dir/build.rs"
for adapter in float_input numpy_input sequence; do
    ln -sf "$root/crates/evalrs-python/src/$adapter.rs" "$source_dir/src/$adapter.rs"
done
for kernel in classification probability ranking regression; do
    ln -sf "$root/benchmarks/minimal_rust/$kernel.rs" "$source_dir/src/$kernel.rs"
done
cp benchmarks/minimal_rust/binding.rs "$source_dir/src/lib.rs"
diagnostic_target="$build/diagnostic"
CARGO_TARGET_DIR="$diagnostic_target" cargo build --manifest-path "$build/source/Cargo.toml" \
    --locked --release -p evalrs-python
CARGO_TARGET_DIR="$diagnostic_target" cargo clippy --manifest-path "$build/source/Cargo.toml" \
    --locked --release -p evalrs-python -- -D warnings

cp "$diagnostic_target/release/lib_minimal_rust.so" "$build/_minimal_rust.so"
dependencies=()
while IFS= read -r -d '' directory; do
    dependencies+=(-L "dependency=$directory")
done < <(find "$production/release" -type d \( -name deps -o -name out \) -print0)
core="$production/release/libevalrs_core.rlib"
native=(
    --edition=2024 -C opt-level=3 -C strip=none -D warnings
    --extern "evalrs_core=$core" "${dependencies[@]}" benchmarks/minimal_rust/native.rs
)
rustc "${native[@]}" -o "$build/minimal-rust-native"
clippy-driver "${native[@]}" --emit=metadata -o "$build/native-clippy.rmeta"
rustc "${native[@]}" --test -o "$build/minimal-rust-tests"
"$build/minimal-rust-tests"
sha256sum "$core" "$build/_minimal_rust.so" "$build/minimal-rust-native" "$build/minimal-rust-tests"
