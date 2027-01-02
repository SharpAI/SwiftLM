#!/usr/bin/env bash
# Install the mlx.metallib that matches an mlx-swift checkout and print its path (the only line on stdout).
# usage: scripts/ci-mlx-metallib.sh <mlx-swift checkout> <venv dir>
#
# The metallib must come from the same MLX release as the C++ the Swift build compiles. That release is the version in the
# checkout's bundled mlx/version.h, so the PyPI wheel is pinned to it. An unpinned `pip install mlx` takes the newest wheel,
# whose kernels need not match the compiled host code: with 0.32.5 against 0.32.4 the mlx-swift-lm tests aborted on a Metal
# pipeline assertion. A missing wheel fails here; there is no fallback to another version.
set -euo pipefail

[ $# -eq 2 ] && [ -n "$2" ] || { echo "usage: $0 <mlx-swift checkout> <venv dir>" >&2; exit 64; }
source "$(dirname "$0")/mlx-metallib-common.sh"
header="$1/Source/Cmlx/mlx/mlx/version.h"
venv="$2"
ver=$(mlx_version "$header")
echo "MLX version of the mlx-swift checkout: $ver" >&2

# An existing path is removed only if it is a venv (it holds pyvenv.cfg); anything else is refused.
if [ -e "$venv" ]; then
    [ -f "$venv/pyvenv.cfg" ] || { echo "::error::$venv exists and is not a Python venv" >&2; exit 1; }
    rm -rf "$venv"
fi
python3 -m venv "$venv" >&2
"$venv/bin/pip" install --quiet "mlx==$ver" >&2

# The metallib ships in the matching mlx-metal wheel.
lib=$(mlx_wheel_metallib "$venv" "$ver") || { echo "::error::missing matching mlx/mlx-metal $ver or metallib in $venv" >&2; exit 1; }
echo "$lib"
