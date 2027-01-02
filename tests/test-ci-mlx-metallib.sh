#!/usr/bin/env bash
# test-ci-mlx-metallib.sh — tests for scripts/ci-mlx-metallib.sh and its use in the workflows (stub python3 and pip: no network).

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ML="$REPO_ROOT/scripts/ci-mlx-metallib.sh"
WF="$REPO_ROOT/.github/workflows"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

PASS=0
FAIL=0
check() {
    if [ "$2" -eq 0 ]; then PASS=$((PASS + 1)); else FAIL=$((FAIL + 1)); echo "FAIL [$1]"; fi
}

mkdir -p "$tmp/bin" "$tmp/sw/Source/Cmlx/mlx/mlx" "$tmp/bad/Source/Cmlx/mlx/mlx" "$tmp/keep"
printf '#define MLX_VERSION_MAJOR 7\n#define MLX_VERSION_MINOR 8\n#define MLX_VERSION_PATCH 9\n' >"$tmp/sw/Source/Cmlx/mlx/mlx/version.h"
echo '// no version here' >"$tmp/bad/Source/Cmlx/mlx/mlx/version.h"
cat >"$tmp/bin/python3" <<'STUB'
#!/usr/bin/env bash
# stands in for `python3 -m venv <dir>`; the pip it creates logs its arguments and "installs" the requested version
v="$3"; mkdir -p "$v/bin"; touch "$v/pyvenv.cfg"
cat >"$v/bin/pip" <<'PIP'
#!/usr/bin/env bash
echo "$*" >>"$STUB_LOG"
echo "pip chatter on stdout"
v=$(cd "$(dirname "$0")/.." && pwd); req="${!#}"; ver="${STUB_METAL_VER:-${req#mlx==}}"
mkdir -p "$v/lib/site-packages/mlx-$ver.dist-info" "$v/lib/site-packages/mlx_metal-$ver.dist-info" "$v/lib/site-packages/mlx/lib"
[ -n "${STUB_NO_LIB:-}" ] || echo lib >"$v/lib/site-packages/mlx/lib/mlx.metallib"
PIP
chmod +x "$v/bin/pip"
STUB
chmod +x "$tmp/bin/python3"
run_ml() { PATH="$tmp/bin:$PATH" STUB_LOG="$tmp/pip.log" bash "$ML" "$@" 2>"$tmp/err"; }

out=$(run_ml "$tmp/sw" "$tmp/venv"); s=$?
[ "$s" -eq 0 ]; check "succeeds for a readable version" $?
[ "$out" = "$tmp/venv/lib/site-packages/mlx/lib/mlx.metallib" ]; check "stdout is only the metallib path" $?
grep -q 'install --quiet mlx==7.8.9$' "$tmp/pip.log"; check "installs the version in version.h" $?
touch "$tmp/venv/stale"; run_ml "$tmp/sw" "$tmp/venv" >/dev/null && [ ! -e "$tmp/venv/stale" ]; check "an existing venv is recreated, not reused" $?
run_ml "$tmp/bad" "$tmp/venv2" >/dev/null; [ $? -ne 0 ] && [ ! -e "$tmp/venv2" ]; check "unreadable version fails before installing" $?
run_ml "$tmp/none" "$tmp/venv3" >/dev/null; [ $? -ne 0 ]; check "missing checkout fails" $?
STUB_METAL_VER=7.9.0 run_ml "$tmp/sw" "$tmp/venv4" >/dev/null; [ $? -ne 0 ]; check "a different mlx-metal release fails" $?
STUB_NO_LIB=1 run_ml "$tmp/sw" "$tmp/venv5" >/dev/null; [ $? -ne 0 ]; check "a wheel without a metallib fails" $?
touch "$tmp/keep/file"; run_ml "$tmp/sw" "$tmp/keep" >/dev/null; [ $? -ne 0 ] && [ -f "$tmp/keep/file" ]; check "refuses to delete a directory that is not a venv" $?
run_ml "$tmp/sw" >/dev/null; [ $? -eq 64 ]; check "wrong usage gives 64" $?
run_ml "$tmp/sw" "" >/dev/null; [ $? -eq 64 ]; check "an empty venv path gives 64" $?

# Workflows: no unpinned wheel, and each metallib install goes through the script.
! grep -Eq "pip3? install.*[ \"']mlx([=<>~! \"']|$)" "$WF"/*.yml; check "no 'pip install mlx' in any workflow" $?
for pair in ci.yml:2 release.yml:1 benchmark.yml:1; do
    n=$(grep -Ec '^ *MLX_LIB=\$\(bash scripts/ci-mlx-metallib\.sh mlx-swift /tmp/mlx_venv\)$' "$WF/${pair%:*}")
    [ "$n" -eq "${pair#*:}" ]; check "${pair%:*}: ${pair#*:} metallib install(s) use the script (found $n)" $?
done

echo "ci-mlx-metallib: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ] && bash "$REPO_ROOT/tests/test-local-metallib.sh"
