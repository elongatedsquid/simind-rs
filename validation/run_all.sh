#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

echo "[1/3] Running Rust clippy (--all-targets) + workspace unit/integration/GPU tests (76 tests)..."
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

echo "[2/3] Building release binary..."
cargo build --release --bin simind-rs

echo "[3/3] Running full 77-check statistical, mathematical, physical & code parity suite..."
python3 validation/validate_parity.py "$@"
