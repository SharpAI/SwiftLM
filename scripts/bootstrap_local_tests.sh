#!/usr/bin/env bash
# Build the test harness and install matching Metal kernels on legacy toolchains.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "=> Building test harness (swift build --build-tests)..."
swift build --build-tests
bash scripts/install-test-metallib.sh
echo "=> Done. Run tests with: swift test --skip-build"
