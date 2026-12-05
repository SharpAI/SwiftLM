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
header="$1/Source/Cmlx/mlx/mlx/version.h"
venv="$2"
[ -f "$header" ] || { echo "::error::no MLX version header at $header" >&2; exit 1; }

ver=$(awk '/#define MLX_VERSION_(MAJOR|MINOR|PATCH) /{v[$2]=$3} END{printf "%s.%s.%s", v["MLX_VERSION_MAJOR"], v["MLX_VERSION_MINOR"], v["MLX_VERSION_PATCH"]}' "$header")
echo "$ver" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$' || { echo "::error::cannot read the MLX version from $header (got '$ver')" >&2; exit 1; }
echo "MLX version of the mlx-swift checkout: $ver" >&2

# An existing path is removed only if it is a venv (it holds pyvenv.cfg); anything else is refused.
if [ -e "$venv" ]; then
    [ -f "$venv/pyvenv.cfg" ] || { echo "::error::$venv exists and is not a Python venv" >&2; exit 1; }
    rm -rf "$venv"
fi
python3 -m venv "$venv" >&2
"$venv/bin/pip" install --quiet "mlx==$ver" >&2

# The metallib ships in the mlx-metal wheel; check that it is the same release too.
metal=$(find "$venv" -type d -name "mlx_metal-$ver.dist-info" | head -n 1)
[ -n "$metal" ] || { echo "::error::mlx-metal $ver is not installed in $venv" >&2; exit 1; }
lib=$(find "$venv" -type f -name mlx.metallib | head -n 1)
[ -n "$lib" ] || { echo "::error::no mlx.metallib in $venv" >&2; exit 1; }
echo "$lib"
