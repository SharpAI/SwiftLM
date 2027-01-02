#!/usr/bin/env bash
# Bind build.sh's Metal output to the complete source tree and the output bytes.
# Unstamped legacy outputs cannot establish provenance and must not be reused.
set -euo pipefail
[ $# -eq 4 ] || { echo "usage: $0 write|check <mlx source> <metallib> <stamp>" >&2; exit 64; }
mode="$1" src="$2" lib="$3" stamp="$4"
[ -d "$src" ] && [ -f "$lib" ] || exit 1
tree=$(cd "$src" && find . -name .git -prune -o -type f -exec shasum -a 256 {} + |
    LC_ALL=C sort | shasum -a 256 | awk '{print $1}')
artifact=$(shasum -a 256 "$lib" | awk '{print $1}')
value="$tree $artifact"
case "$mode" in
    write) printf '%s\n' "$value" > "$stamp" ;;
    check) [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$value" ] ;;
    *) exit 64 ;;
esac
