#!/usr/bin/env bash
# Shared validation for the CI installer and local test installer.
mlx_version() {
    local header="$1" ver
    [ -f "$header" ] || { echo "error: no MLX version header at $header" >&2; return 1; }
    ver=$(awk '/#define MLX_VERSION_(MAJOR|MINOR|PATCH) /{v[$2]=$3} END{printf "%s.%s.%s", v["MLX_VERSION_MAJOR"], v["MLX_VERSION_MINOR"], v["MLX_VERSION_PATCH"]}' "$header")
    [[ "$ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "error: invalid MLX version in $header" >&2; return 1; }
    echo "$ver"
}

# Print a library only when both installed distributions match the requested release.
mlx_wheel_metallib() {
    local venv="$1" ver="$2" metal mlx lib
    [ -f "$venv/pyvenv.cfg" ] || return 1
    # Reject mixed versions and use the library adjacent to the wheel metadata.
    metal=$(find "$venv" -type d -name 'mlx_metal-*.dist-info' -print)
    mlx=$(find "$venv" -type d -name 'mlx-*.dist-info' -print)
    [ "${metal##*/}" = "mlx_metal-$ver.dist-info" ] &&
        [ "${mlx##*/}" = "mlx-$ver.dist-info" ] || return 1
    [ "${metal%/*}" = "${mlx%/*}" ] || return 1
    lib="${metal%/*}/mlx/lib/mlx.metallib"
    [ -f "$lib" ] || return 1
    echo "$lib"
}
