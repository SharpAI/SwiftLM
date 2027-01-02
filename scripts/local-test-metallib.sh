#!/usr/bin/env bash
# Print a matching library for the legacy SwiftPM layout. Never remove a caller's venv.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/mlx-metallib-common.sh

if [ -f mlx-swift/Source/Cmlx/mlx/mlx/version.h ]; then
    checkout=mlx-swift
else
    checkout=.build/checkouts/mlx-swift
fi
src="$checkout/Source/Cmlx/mlx"
ver=$(mlx_version "$src/mlx/version.h")

# Only the stamped CMake output is trusted; .build/release may contain an old wheel.
built=""
if [ -d .build/metallib_build ]; then
    built=$(find .build/metallib_build -type f -name mlx.metallib -print | sed -n '1p')
fi
if [ -n "$built" ] && bash scripts/local-metallib-stamp.sh check "$src" "$built" .build/metallib_build/.swiftlm-metallib-stamp; then
    echo "$built"
    exit 0
fi
if [ -n "$built" ]; then
    echo "Ignoring unstamped or changed native metallib; using the pinned wheel." >&2
fi

venv="${MLX_METALLIB_VENV:-${TMPDIR:-/tmp}/swiftlm_mlx_venv}"
if lib=$(mlx_wheel_metallib "$venv" "$ver"); then
    echo "$lib"
    exit 0
fi

# Keep an existing venv intact, including when its version has changed. Each new
# install uses a fresh child of a dedicated cache, reusable on subsequent calls.
cache="$venv.swiftlm-cache"
for candidate in "$cache"/mlx-*/venv; do
    [ -f "${candidate%/venv}/.ready" ] || continue
    if lib=$(mlx_wheel_metallib "$candidate" "$ver"); then
        echo "$lib"
        exit 0
    fi
done
mkdir -p "$cache"
slot=$(mktemp -d "$cache/mlx-XXXXXXXX")
if ! lib=$(bash scripts/ci-mlx-metallib.sh "$checkout" "$slot/venv"); then
    rm -rf "$slot"
    exit 1
fi
touch "$slot/.ready"
echo "$lib"
