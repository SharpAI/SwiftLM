#!/usr/bin/env bash
# test-ci-verify-artifact.sh — unit tests for scripts/ci-verify-artifact.sh (issue #281).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VERIFY="$REPO_ROOT/scripts/ci-verify-artifact.sh"

TMP_ROOT="$(mktemp -d)"
trap 'rm -rf "$TMP_ROOT"' EXIT

PASS=0
FAIL=0

assert_eq() {
    local label="$1" got="$2" want="$3"
    if [ "$got" = "$want" ]; then
        PASS=$((PASS + 1))
    else
        echo "FAIL [$label]: got='$got' want='$want'"
        FAIL=$((FAIL + 1))
    fi
}

assert_contains() {
    local label="$1" haystack="$2" needle="$3"
    case "$haystack" in
        *"$needle"*)
            PASS=$((PASS + 1))
            ;;
        *)
            echo "FAIL [$label]: expected '$needle' in output:"
            echo "$haystack"
            FAIL=$((FAIL + 1))
            ;;
    esac
}

run_case() {
    local out_file="$1"
    shift
    local rc=0
    LAST_OUT="$(GITHUB_OUTPUT="$out_file" /bin/bash "$VERIFY" "$@" 2>&1)" || rc=$?
    LAST_RC="$rc"
}

# 1. Valid artifact directory with non-empty SwiftLM and mlx.metallib
d="$TMP_ROOT/case1/.build/release"
out="$TMP_ROOT/case1.out"
mkdir -p "$d"
printf '#!/bin/sh\necho ok\n' > "$d/SwiftLM"
chmod 644 "$d/SwiftLM"
printf 'metallib-bytes' > "$d/mlx.metallib"
run_case "$out" --on-missing fail "$d"
assert_eq "valid rc" "$LAST_RC" "0"
assert_eq "valid output" "$(cat "$out")" "ready=true"
assert_eq "valid chmod +x" "$([ -x "$d/SwiftLM" ] && echo yes || echo no)" "yes"

# 2. Missing directory with --on-missing fail
d="$TMP_ROOT/case2_missing/.build/release"
out="$TMP_ROOT/case2.out"
run_case "$out" --on-missing fail "$d"
assert_eq "missing dir rc" "$LAST_RC" "1"
assert_eq "missing dir output" "$(cat "$out")" "ready=false"
assert_contains "missing dir error" "$LAST_OUT" "::error::swiftlm-architecture download did not produce"

# 3. Empty directory (silent download-artifact success) with --on-missing fail
d="$TMP_ROOT/case3_empty/.build/release"
out="$TMP_ROOT/case3.out"
mkdir -p "$d"
run_case "$out" --on-missing fail "$d"
assert_eq "empty dir rc" "$LAST_RC" "1"
assert_eq "empty dir output" "$(cat "$out")" "ready=false"
assert_eq "empty dir cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"
assert_contains "empty dir missing list" "$LAST_OUT" "(missing: $d/SwiftLM, $d/mlx.metallib)"

# 4. Partial download missing SwiftLM with --on-missing retry cleans directory and exits 0
d="$TMP_ROOT/case4_no_bin/.build/release"
out="$TMP_ROOT/case4.out"
mkdir -p "$d"
printf 'metallib-bytes' > "$d/mlx.metallib"
run_case "$out" --on-missing retry "$d"
assert_eq "retry missing bin rc" "$LAST_RC" "0"
assert_eq "retry missing bin output" "$(cat "$out")" "ready=false"
assert_eq "retry missing bin cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"
assert_contains "retry missing bin warning" "$LAST_OUT" "::warning::swiftlm-architecture download did not produce"

# 5. Partial download missing mlx.metallib with --on-missing retry cleans directory and exits 0
d="$TMP_ROOT/case5_no_metallib/.build/release"
out="$TMP_ROOT/case5.out"
mkdir -p "$d"
printf 'binary-bytes' > "$d/SwiftLM"
run_case "$out" --on-missing retry "$d"
assert_eq "retry missing metallib rc" "$LAST_RC" "0"
assert_eq "retry missing metallib output" "$(cat "$out")" "ready=false"
assert_eq "retry missing metallib cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"
assert_contains "retry missing metallib names file" "$LAST_OUT" "$d/mlx.metallib"

# 6. Zero-byte binary or zero-byte metallib is rejected and cleaned
d="$TMP_ROOT/case6_zero_bin/.build/release"
out="$TMP_ROOT/case6.out"
mkdir -p "$d"
: > "$d/SwiftLM"
printf 'metallib-bytes' > "$d/mlx.metallib"
run_case "$out" --on-missing fail "$d"
assert_eq "zero bin rc" "$LAST_RC" "1"
assert_eq "zero bin cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"

d="$TMP_ROOT/case6_zero_metal/.build/release"
out="$TMP_ROOT/case6b.out"
mkdir -p "$d"
printf 'binary-bytes' > "$d/SwiftLM"
: > "$d/mlx.metallib"
run_case "$out" --on-missing fail "$d"
assert_eq "zero metallib rc" "$LAST_RC" "1"
assert_eq "zero metallib cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"

# 7. --on-missing fallback cleans partial directory and exits 0 with ready=false
d="$TMP_ROOT/case7_fallback/.build/release"
out="$TMP_ROOT/case7.out"
mkdir -p "$d"
printf 'stale-partial' > "$d/stale.tmp"
run_case "$out" --on-missing fallback "$d"
assert_eq "fallback rc" "$LAST_RC" "0"
assert_eq "fallback output" "$(cat "$out")" "ready=false"
assert_eq "fallback cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"
assert_contains "fallback warning" "$LAST_OUT" "before fallback build"

# 8. --binary-only succeeds without mlx.metallib and sets +x
d="$TMP_ROOT/case8_bin_only/.build/release"
out="$TMP_ROOT/case8.out"
mkdir -p "$d"
printf 'binary-bytes' > "$d/SwiftLM"
chmod 644 "$d/SwiftLM"
run_case "$out" --binary-only --on-missing fail "$d"
assert_eq "binary-only ok rc" "$LAST_RC" "0"
assert_eq "binary-only ok output" "$(cat "$out")" "ready=true"
assert_eq "binary-only chmod +x" "$([ -x "$d/SwiftLM" ] && echo yes || echo no)" "yes"

# 9. --binary-only fails with fallback build error when SwiftLM is missing
d="$TMP_ROOT/case9_bin_only_fail/.build/release"
out="$TMP_ROOT/case9.out"
mkdir -p "$d"
run_case "$out" --binary-only --on-missing fail "$d"
assert_eq "binary-only fail rc" "$LAST_RC" "1"
assert_eq "binary-only fail output" "$(cat "$out")" "ready=false"
assert_contains "binary-only fail error" "$LAST_OUT" "::error::fallback release build did not produce"

# 10. Unsafe directory paths are rejected with exit 2 and temp dirs stay untouched
mkdir -p "$TMP_ROOT/guard_dir/.build" "$TMP_ROOT/guard_dir/x.build/release"
for bad in "" "/" "///" "." ".." "$TMP_ROOT/guard_dir" "$TMP_ROOT/guard_dir/.build" "$TMP_ROOT/guard_dir/x.build/release"; do
    out="$TMP_ROOT/case10.out"
    : > "$out"
    run_case "$out" "$bad"
    assert_eq "unsafe path '$bad' rc" "$LAST_RC" "2"
done
assert_eq "guard dir preserved" "$([ -d "$TMP_ROOT/guard_dir/.build" ] && echo exists || echo gone)" "exists"
assert_eq "guard x.build/release preserved" "$([ -d "$TMP_ROOT/guard_dir/x.build/release" ] && echo exists || echo gone)" "exists"

# 11. Invalid flag or mode exits 2
out="$TMP_ROOT/case11.out"
run_case "$out" --on-missing bogus "$TMP_ROOT/unused/.build/release"
assert_eq "invalid mode rc" "$LAST_RC" "2"
run_case "$out" --unknown-flag "$TMP_ROOT/unused/.build/release"
assert_eq "unknown flag rc" "$LAST_RC" "2"

# 12. A failed or unfinished download is rejected even when both files are non-empty
n=0
for mode in retry fallback fail; do
    n=$((n + 1))
    d="$TMP_ROOT/case12_$n/.build/release"
    out="$TMP_ROOT/case12_$n.out"
    mkdir -p "$d"
    printf 'truncated' > "$d/SwiftLM"
    printf 'truncated' > "$d/mlx.metallib"
    run_case "$out" --download-ok false --on-missing "$mode" "$d"
    want_rc=0
    [ "$mode" = "fail" ] && want_rc=1
    assert_eq "download failed $mode rc" "$LAST_RC" "$want_rc"
    assert_eq "download failed $mode output" "$(cat "$out")" "ready=false"
    assert_eq "download failed $mode cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"
    assert_contains "download failed $mode reason" "$LAST_OUT" "download step failed or did not finish"
done

# 13. --download-ok true accepts a good artifact; any other value is a usage error
d="$TMP_ROOT/case13/.build/release"
out="$TMP_ROOT/case13.out"
mkdir -p "$d"
printf 'binary-bytes' > "$d/SwiftLM"
printf 'metallib-bytes' > "$d/mlx.metallib"
run_case "$out" --download-ok true "$d"
assert_eq "download ok rc" "$LAST_RC" "0"
assert_eq "download ok output" "$(cat "$out")" "ready=true"
run_case "$out" --download-ok "" "$d"
assert_eq "empty download-ok rc" "$LAST_RC" "2"

# 14. Relative .build/release (CI invocation) and trailing slash are accepted
mkdir -p "$TMP_ROOT/case14_rel/.build/release"
printf 'binary-bytes' > "$TMP_ROOT/case14_rel/.build/release/SwiftLM"
printf 'metallib-bytes' > "$TMP_ROOT/case14_rel/.build/release/mlx.metallib"
out="$TMP_ROOT/case14_rel.out"
rc=0
(cd "$TMP_ROOT/case14_rel" && GITHUB_OUTPUT="$out" /bin/bash "$VERIFY" --download-ok true .build/release/) >/dev/null 2>&1 || rc=$?
assert_eq "relative .build/release/ rc" "$rc" "0"
assert_eq "relative .build/release/ output" "$(cat "$out")" "ready=true"

echo "ci-verify-artifact tests: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
