#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "[1/4] Verifying zero .github/workflows files exist..."
if [ -d ".github/workflows" ]; then
    echo "ERROR: .github/workflows directory exists; CI must remain 100% local." >&2
    exit 1
fi
if find . -maxdepth 4 -path "*/.github/workflows*" -print -quit | grep -q .; then
    echo "ERROR: .github/workflows files found; CI must remain 100% local." >&2
    exit 1
fi

echo "[2/4] Checking formatting with cargo fmt --all -- --check..."
cargo fmt --all -- --check

echo "[3/4] Running Clippy lint gate across all targets..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[4/4] Running full workspace test suite in release mode..."
cargo test --workspace --release

echo "All local verification checks passed."
