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

# 15. --write-checksums emits checksums_sha256 and --verify-checksums accepts matching files
d="$TMP_ROOT/case15/.build/release"
wout="$TMP_ROOT/case15_write.out"
vout="$TMP_ROOT/case15_verify.out"
mkdir -p "$d"
printf '#!/bin/sh\necho ok\n' > "$d/SwiftLM"
chmod 644 "$d/SwiftLM"
printf 'metallib-bytes' > "$d/mlx.metallib"
run_case "$wout" --write-checksums "$d"
assert_eq "write checksums rc" "$LAST_RC" "0"
assert_eq "SHA256SUMS created" "$([ -s "$d/SHA256SUMS" ] && echo yes || echo no)" "yes"
manifest_line="$(cat "$wout")"
manifest_sha="${manifest_line#checksums_sha256=}"
assert_eq "write checksums output prefix" "${manifest_line%%=*}" "checksums_sha256"
assert_eq "write checksums digest length" "${#manifest_sha}" "64"

: > "$vout"
run_case "$vout" --download-ok true --verify-checksums --expected-checksums-sha256 "$manifest_sha" --on-missing fail "$d"
assert_eq "verify manifest sha rc" "$LAST_RC" "0"
assert_eq "verify manifest sha output" "$(cat "$vout")" "ready=true"
assert_eq "verify checksums chmod +x" "$([ -x "$d/SwiftLM" ] && echo yes || echo no)" "yes"
assert_contains "verify checksums log" "$LAST_OUT" "Verified SHA-256 checksums against $d/SHA256SUMS"

# 16. --write-checksums fails with rc 1 when required files are missing/empty without deleting dir
d="$TMP_ROOT/case16/.build/release"
out="$TMP_ROOT/case16.out"
mkdir -p "$d"
printf 'binary-bytes' > "$d/SwiftLM"
run_case "$out" --write-checksums "$d"
assert_eq "write checksums missing metallib rc" "$LAST_RC" "1"
assert_eq "write checksums keeps dir" "$([ -d "$d" ] && echo exists || echo gone)" "exists"
assert_eq "write checksums no SHA256SUMS" "$([ -e "$d/SHA256SUMS" ] && echo exists || echo absent)" "absent"

# 17. Corrupted SwiftLM (digest mismatch with --download-ok true) is rejected and cleaned in all modes
n=0
for mode in retry fallback fail; do
    n=$((n + 1))
    d="$TMP_ROOT/case17_$n/.build/release"
    wout="$TMP_ROOT/case17_${n}_write.out"
    vout="$TMP_ROOT/case17_${n}_verify.out"
    mkdir -p "$d"
    printf 'good-binary-bytes' > "$d/SwiftLM"
    printf 'good-metallib-bytes' > "$d/mlx.metallib"
    run_case "$wout" --write-checksums "$d"
    msha="$(sed 's/^checksums_sha256=//' "$wout")"
    printf 'bad!-binary-bytes' > "$d/SwiftLM"
    run_case "$vout" --download-ok true --verify-checksums --expected-checksums-sha256 "$msha" --on-missing "$mode" "$d"
    want_rc=0
    [ "$mode" = "fail" ] && want_rc=1
    assert_eq "corrupted binary $mode rc" "$LAST_RC" "$want_rc"
    assert_eq "corrupted binary $mode output" "$(cat "$vout")" "ready=false"
    assert_eq "corrupted binary $mode cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"
    assert_contains "corrupted binary $mode reason" "$LAST_OUT" "checksum mismatch: $d/SwiftLM"
done

# 18. Corrupted mlx.metallib is rejected and cleaned
d="$TMP_ROOT/case18/.build/release"
wout="$TMP_ROOT/case18_write.out"
vout="$TMP_ROOT/case18_verify.out"
mkdir -p "$d"
printf 'good-binary-bytes' > "$d/SwiftLM"
printf 'good-metallib-bytes' > "$d/mlx.metallib"
run_case "$wout" --write-checksums "$d"
msha="$(sed 's/^checksums_sha256=//' "$wout")"
printf 'corrupted-metallib!' > "$d/mlx.metallib"
run_case "$vout" --download-ok true --verify-checksums --expected-checksums-sha256 "$msha" --on-missing fail "$d"
assert_eq "corrupted metallib rc" "$LAST_RC" "1"
assert_eq "corrupted metallib output" "$(cat "$vout")" "ready=false"
assert_eq "corrupted metallib cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"
assert_contains "corrupted metallib reason" "$LAST_OUT" "checksum mismatch: $d/mlx.metallib"

# 19. Missing or empty SHA256SUMS is rejected when --verify-checksums is set
dummy_sha="0000000000000000000000000000000000000000000000000000000000000000"
d="$TMP_ROOT/case19a/.build/release"
out="$TMP_ROOT/case19a.out"
mkdir -p "$d"
printf 'binary-bytes' > "$d/SwiftLM"
printf 'metallib-bytes' > "$d/mlx.metallib"
run_case "$out" --download-ok true --verify-checksums --expected-checksums-sha256 "$dummy_sha" --on-missing fail "$d"
assert_eq "missing checksum file rc" "$LAST_RC" "1"
assert_eq "missing checksum file output" "$(cat "$out")" "ready=false"
assert_eq "missing checksum file cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"
assert_contains "missing checksum file reason" "$LAST_OUT" "missing checksum file: $d/SHA256SUMS"

d="$TMP_ROOT/case19b/.build/release"
out="$TMP_ROOT/case19b.out"
mkdir -p "$d"
printf 'binary-bytes' > "$d/SwiftLM"
printf 'metallib-bytes' > "$d/mlx.metallib"
: > "$d/SHA256SUMS"
run_case "$out" --download-ok true --verify-checksums --expected-checksums-sha256 "$dummy_sha" --on-missing fail "$d"
assert_eq "empty checksum file rc" "$LAST_RC" "1"
assert_eq "empty checksum file cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"

# 20. Manifest SHA-256 mismatch rejects even self-consistent tampered SHA256SUMS
d="$TMP_ROOT/case20/.build/release"
wout="$TMP_ROOT/case20_write.out"
vout="$TMP_ROOT/case20_verify.out"
mkdir -p "$d"
printf 'tampered-binary' > "$d/SwiftLM"
printf 'tampered-metallib' > "$d/mlx.metallib"
run_case "$wout" --write-checksums "$d"
wrong_sha="0000000000000000000000000000000000000000000000000000000000000000"
run_case "$vout" --download-ok true --expected-checksums-sha256 "$wrong_sha" --on-missing fail "$d"
assert_eq "manifest mismatch rc" "$LAST_RC" "1"
assert_eq "manifest mismatch output" "$(cat "$vout")" "ready=false"
assert_eq "manifest mismatch cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"
assert_contains "manifest mismatch reason" "$LAST_OUT" "checksum manifest mismatch: $d/SHA256SUMS"

# 21. Malformed, incomplete, duplicate, or unexpected entries in SHA256SUMS are rejected
# Use real file digests so each case can only fail via parser validation, not hash mismatch.
ref_d="$TMP_ROOT/case21_ref/.build/release"
ref_out="$TMP_ROOT/case21_ref.out"
mkdir -p "$ref_d"
printf 'binary-bytes' > "$ref_d/SwiftLM"
printf 'metallib-bytes' > "$ref_d/mlx.metallib"
run_case "$ref_out" --write-checksums "$ref_d"
real_bin_sha="$(awk '$2 == "SwiftLM" {print $1}' "$ref_d/SHA256SUMS")"
real_met_sha="$(awk '$2 == "mlx.metallib" {print $1}' "$ref_d/SHA256SUMS")"
upper_bin_sha="$(printf '%s' "$real_bin_sha" | tr 'a-f' 'A-F')"

test_sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}

run_malformed_case() {
    local idx="$1" label="$2" want_err="$3" content="$4"
    local d="$TMP_ROOT/case21_$idx/.build/release"
    local out="$TMP_ROOT/case21_$idx.out"
    local msha=""
    mkdir -p "$d"
    printf 'binary-bytes' > "$d/SwiftLM"
    printf 'metallib-bytes' > "$d/mlx.metallib"
    printf '%s' "$content" > "$d/SHA256SUMS"
    msha="$(test_sha256_file "$d/SHA256SUMS")"
    run_case "$out" --download-ok true --verify-checksums --expected-checksums-sha256 "$msha" --on-missing fail "$d"
    assert_eq "malformed SHA256SUMS ($label) rc" "$LAST_RC" "1"
    assert_eq "malformed SHA256SUMS ($label) output" "$(cat "$out")" "ready=false"
    assert_eq "malformed SHA256SUMS ($label) cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"
    assert_contains "malformed SHA256SUMS ($label) reason" "$LAST_OUT" "$want_err"
}

run_malformed_case 1 "missing metallib" "incomplete checksum file" "${real_bin_sha}  SwiftLM
"
run_malformed_case 2 "duplicate SwiftLM" "duplicate SwiftLM entry" "${real_bin_sha}  SwiftLM
${real_bin_sha}  SwiftLM
"
run_malformed_case 3 "unexpected extra file" "unexpected entry 'extra.bin'" "${real_bin_sha}  SwiftLM
${real_met_sha}  mlx.metallib
${real_bin_sha}  extra.bin
"
run_malformed_case 4 "single-space separator" "malformed checksum entry" "${real_bin_sha} SwiftLM
${real_met_sha}  mlx.metallib
"
run_malformed_case 5 "uppercase digest" "invalid sha256 digest" "${upper_bin_sha}  SwiftLM
${real_met_sha}  mlx.metallib
"
run_malformed_case 6 "trailing blank line" "malformed checksum entry" "${real_bin_sha}  SwiftLM
${real_met_sha}  mlx.metallib

"

# 22. Invalid checksum flags or conflicting modes exit 2 without deleting dir
d="$TMP_ROOT/case22/.build/release"
out="$TMP_ROOT/case22.out"
mkdir -p "$d"
printf 'binary-bytes' > "$d/SwiftLM"
printf 'metallib-bytes' > "$d/mlx.metallib"
run_case "$out" --verify-checksums "$d"
assert_eq "verify-checksums without expected digest rc" "$LAST_RC" "2"
assert_contains "verify-checksums without expected digest error" "$LAST_OUT" "--verify-checksums requires --expected-checksums-sha256"
run_case "$out" --expected-checksums-sha256 "" "$d"
assert_eq "empty expected-checksums-sha256 rc" "$LAST_RC" "2"
run_case "$out" --expected-checksums-sha256 "not-a-sha256" "$d"
assert_eq "non-hex expected-checksums-sha256 rc" "$LAST_RC" "2"
run_case "$out" --expected-checksums-sha256 "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" "$d"
assert_eq "uppercase expected-checksums-sha256 rc" "$LAST_RC" "2"
run_case "$out" --verify-checksums --binary-only "$d"
assert_eq "verify-checksums + binary-only rc" "$LAST_RC" "2"
run_case "$out" --write-checksums --verify-checksums "$d"
assert_eq "write + verify rc" "$LAST_RC" "2"
run_case "$out" --write-checksums --binary-only "$d"
assert_eq "write + binary-only rc" "$LAST_RC" "2"
run_case "$out" --write-checksums --download-ok false "$d"
assert_eq "write + download-ok rc" "$LAST_RC" "2"
run_case "$out" --write-checksums "$TMP_ROOT/guard_dir"
assert_eq "write unsafe path rc" "$LAST_RC" "2"
assert_eq "case22 dir preserved after usage errors" "$([ -d "$d" ] && echo exists || echo gone)" "exists"

# 23. Relative .build/release/ write + verify round-trip
mkdir -p "$TMP_ROOT/case23_rel/.build/release"
printf 'binary-bytes' > "$TMP_ROOT/case23_rel/.build/release/SwiftLM"
printf 'metallib-bytes' > "$TMP_ROOT/case23_rel/.build/release/mlx.metallib"
wout="$TMP_ROOT/case23_write.out"
vout="$TMP_ROOT/case23_verify.out"
rc=0
(cd "$TMP_ROOT/case23_rel" && GITHUB_OUTPUT="$wout" /bin/bash "$VERIFY" --write-checksums .build/release/) >/dev/null 2>&1 || rc=$?
assert_eq "relative write-checksums rc" "$rc" "0"
msha="$(sed 's/^checksums_sha256=//' "$wout")"
rc=0
(cd "$TMP_ROOT/case23_rel" && GITHUB_OUTPUT="$vout" /bin/bash "$VERIFY" --download-ok true --verify-checksums --expected-checksums-sha256 "$msha" --on-missing fail .build/release/) >/dev/null 2>&1 || rc=$?
assert_eq "relative verify-checksums rc" "$rc" "0"
assert_eq "relative verify-checksums output" "$(cat "$vout")" "ready=true"

# 24. --download-ok false still rejects and cleans even when checksums match
d="$TMP_ROOT/case24/.build/release"
wout="$TMP_ROOT/case24_write.out"
vout="$TMP_ROOT/case24_verify.out"
mkdir -p "$d"
printf 'binary-bytes' > "$d/SwiftLM"
printf 'metallib-bytes' > "$d/mlx.metallib"
run_case "$wout" --write-checksums "$d"
msha="$(sed 's/^checksums_sha256=//' "$wout")"
run_case "$vout" --download-ok false --verify-checksums --expected-checksums-sha256 "$msha" --on-missing retry "$d"
assert_eq "download-ok false with matching checksums rc" "$LAST_RC" "0"
assert_eq "download-ok false with matching checksums output" "$(cat "$vout")" "ready=false"
assert_eq "download-ok false with matching checksums cleaned" "$([ -e "$d" ] && echo exists || echo gone)" "gone"
assert_contains "download-ok false with matching checksums reason" "$LAST_OUT" "download step failed or did not finish"

echo "ci-verify-artifact tests: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
