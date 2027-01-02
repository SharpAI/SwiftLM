#!/usr/bin/env bash
# Offline fixture for the legacy and embedded local test installation paths.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
repo="$tmp/repo"
mkdir -p "$repo/scripts" "$repo/mlx-swift/Source/Cmlx/mlx/mlx" "$tmp/bin"
cp "$root"/scripts/{bootstrap_local_tests,install-test-metallib,ci-mlx-metallib,mlx-metallib-common,local-metallib-stamp,local-test-metallib,check-metal-toolchain}.sh "$repo/scripts/"
header="$repo/mlx-swift/Source/Cmlx/mlx/mlx/version.h"
version() {
    printf '#define MLX_VERSION_MAJOR 1\n#define MLX_VERSION_MINOR 2\n#define MLX_VERSION_PATCH %s\n' "$1" > "$header"
}
version 3
cat > "$tmp/bin/python3" <<'STUB'
#!/usr/bin/env bash
[ "$1" = -m ] && [ "$2" = venv ]
v="$3"
mkdir -p "$v/bin"
touch "$v/pyvenv.cfg"
cat > "$v/bin/pip" <<'PIP'
#!/usr/bin/env bash
echo "$*" >> "$PIP_LOG"
v=$(cd "$(dirname "$0")/.." && pwd)
ver="${!#}"; ver="${ver#mlx==}"
metal="${STUB_METAL_VER:-$ver}"
mkdir -p "$v/lib/site-packages/mlx-$ver.dist-info" "$v/lib/site-packages/mlx_metal-$metal.dist-info" "$v/lib/site-packages/mlx/lib"
[ -n "${STUB_NO_LIB:-}" ] || echo "metal-$ver" > "$v/lib/site-packages/mlx/lib/mlx.metallib"
PIP
chmod +x "$v/bin/pip"
STUB
cat > "$tmp/bin/swift" <<'STUB'
#!/usr/bin/env bash
[ "$*" = "build --build-tests" ]
mkdir -p .build/arm64-apple-macosx/debug/Test.xctest/Contents/MacOS
ln -sfn arm64-apple-macosx/debug .build/debug
STUB
cat > "$tmp/bin/xcrun" <<'STUB'
#!/usr/bin/env bash
exit 0
STUB
chmod +x "$tmp/bin/"*
export PATH="$tmp/bin:$PATH" PIP_LOG="$tmp/pip.log" MLX_METALLIB_VENV="$tmp/user-venv"
mkdir -p "$MLX_METALLIB_VENV"
touch "$MLX_METALLIB_VENV/keep"
cd "$repo"
bash scripts/bootstrap_local_tests.sh > "$tmp/out"
grep -q 'mlx==1.2.3$' "$PIP_LOG"
[ "$(cat .build/debug/mlx.metallib)" = metal-1.2.3 ]
[ "$(cat .build/debug/Test.xctest/Contents/MacOS/default.metallib)" = metal-1.2.3 ]
[ -f "$MLX_METALLIB_VENV/keep" ]
bash scripts/install-test-metallib.sh debug >> "$tmp/out"
[ "$(wc -l < "$PIP_LOG" | tr -d ' ')" = 1 ]

# A version change must not use the old wheel or delete the user's directory.
version 4
bash scripts/install-test-metallib.sh debug >> "$tmp/out"
[ "$(cat .build/debug/mlx.metallib)" = metal-1.2.4 ]
[ "$(wc -l < "$PIP_LOG" | tr -d ' ')" = 2 ]
[ -f "$MLX_METALLIB_VENV/keep" ]

# A mismatched metal distribution and a missing library both fail closed.
version 5
if STUB_METAL_VER=9.9.9 bash scripts/install-test-metallib.sh debug > "$tmp/out" 2>&1; then exit 1; fi
if STUB_NO_LIB=1 bash scripts/install-test-metallib.sh debug > "$tmp/out" 2>&1; then exit 1; fi
[ "$(cat .build/debug/mlx.metallib)" = metal-1.2.4 ]

# A stamped native output is reusable only for the same source and bytes.
mkdir -p .build/metallib_build/lib .build/arm64-apple-macosx/release
echo native > .build/metallib_build/lib/mlx.metallib
src=mlx-swift/Source/Cmlx/mlx
lib=.build/metallib_build/lib/mlx.metallib
stamp=.build/metallib_build/.swiftlm-metallib-stamp
bash scripts/local-metallib-stamp.sh write "$src" "$lib" "$stamp"
ln -s ../../metallib_build/lib/mlx.metallib .build/arm64-apple-macosx/release/mlx.metallib
ln -s arm64-apple-macosx/release .build/release
before=$(wc -l < "$PIP_LOG")
bash scripts/install-test-metallib.sh release >> "$tmp/out"
[ "$(cat .build/release/default.metallib)" = native ]
[ "$(wc -l < "$PIP_LOG")" = "$before" ]
echo changed >> "$header"
# Source changes invalidate the native stamp even at the same version.
if bash scripts/local-metallib-stamp.sh check "$src" "$lib" "$stamp"; then exit 1; fi
bash scripts/install-test-metallib.sh release >> "$tmp/out"
[ "$(cat .build/release/default.metallib)" = metal-1.2.5 ]
[ "$(cat "$lib")" = native ]
[ ! -L .build/release/mlx.metallib ]
version 6
bash scripts/install-test-metallib.sh release >> "$tmp/out"
[ "$(cat .build/release/default.metallib)" = metal-1.2.6 ]
echo tampered >> "$lib"
if bash scripts/local-metallib-stamp.sh check "$src" "$lib" "$stamp"; then exit 1; fi

# Embedded layout must not copy or fetch, including on a repeated invocation.
mkdir -p .build/out/Products/Debug/Test.xctest/Contents/MacOS
before=$(wc -l < "$PIP_LOG")
bash scripts/bootstrap_local_tests.sh > "$tmp/out"
bash scripts/install-test-metallib.sh debug >> "$tmp/out"
[ ! -e .build/out/Products/Debug/Test.xctest/Contents/MacOS/mlx.metallib ]
[ "$(wc -l < "$PIP_LOG")" = "$before" ]
echo "local-metallib: PASS"
