#!/usr/bin/env bash
set -euo pipefail

# Two-step Profile-Guided Optimization (PGO) release build for simind-rs.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PGO_DIR="/tmp/simind_rs_pgo_data"
LLVM_PROFDATA="$(find "$(rustc --print sysroot)" -name 'llvm-profdata' | head -n 1)"
if [[ -z "${LLVM_PROFDATA}" ]]; then
  LLVM_PROFDATA="$(command -v llvm-profdata)"
fi

rm -rf "${PGO_DIR}"
mkdir -p "${PGO_DIR}"

echo "[1/3] Building instrumented binary..."
RUSTFLAGS="-C target-cpu=native -C profile-generate=${PGO_DIR}" \
  cargo build --release --manifest-path "${ROOT_DIR}/Cargo.toml" --bin simind-rs

echo "[2/3] Collecting profile on examples/simind.toml (2M histories)..."
"${ROOT_DIR}/target/release/simind-rs" "${ROOT_DIR}/examples/simind.toml" \
  -o "/tmp/simind_rs_pgo_out" -n 2000000 -j 1 >/dev/null
"${LLVM_PROFDATA}" merge -o "${PGO_DIR}/merged.profdata" "${PGO_DIR}"/*.profraw

echo "[3/3] Rebuilding PGO-optimized binary..."
RUSTFLAGS="-C target-cpu=native -C profile-use=${PGO_DIR}/merged.profdata -C llvm-args=-pgo-warn-missing-function" \
  cargo build --release --manifest-path "${ROOT_DIR}/Cargo.toml" --bin simind-rs

echo "PGO build complete: ${ROOT_DIR}/target/release/simind-rs"
