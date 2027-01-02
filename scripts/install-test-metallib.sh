#!/usr/bin/env bash
# Install the matching MLX library into legacy SwiftPM test products.
# Usage: scripts/install-test-metallib.sh [debug|release] (default: both)
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    "") CONFIGS=(debug release) ;;
    debug|release) CONFIGS=("$1") ;;
    *) echo "usage: $0 [debug|release]" >&2; exit 64 ;;
esac
[ $# -le 1 ] || { echo "usage: $0 [debug|release]" >&2; exit 64; }

# Swift 6.4 embeds the library; copying into signed bundles breaks incremental builds.
if [ -d .build/out ]; then
    bash scripts/check-metal-toolchain.sh
    echo "Swift 6.4+ build layout: metallib is embedded, nothing to install."
    exit 0
fi
[ -d .build ] || { echo "error: run swift build --build-tests first" >&2; exit 1; }
METALLIB=$(bash scripts/local-test-metallib.sh)
echo "Using $METALLIB"
copy_lib() {
    local dest="$1"
    [ ! -d "$dest" ] || { echo "error: destination is a directory: $dest" >&2; return 1; }
    if [ ! "$METALLIB" -ef "$dest" ]; then
        # Replace the directory entry rather than following an old symlink.
        local tmp
        tmp=$(mktemp "${dest}.XXXXXX")
        if cp -p "$METALLIB" "$tmp" && mv -f "$tmp" "$dest"; then :; else rm -f "$tmp"; return 1; fi
    fi
}
installed=0
for config in "${CONFIGS[@]}"; do
    for dir in .build/*/"$config" .build/"$config"; do
        [ -d "$dir" ] || continue
        copy_lib "$dir/mlx.metallib"
        copy_lib "$dir/default.metallib"
        installed=$((installed + 1))
    done
done
while IFS= read -r dir; do
    copy_lib "$dir/mlx.metallib"
    copy_lib "$dir/default.metallib"
    installed=$((installed + 1))
done < <(find .build -type d -path '*.xctest/Contents/MacOS' -print)
[ "$installed" -gt 0 ] || { echo "error: no test build directories found" >&2; exit 1; }
echo "Installed into $installed location(s)."
