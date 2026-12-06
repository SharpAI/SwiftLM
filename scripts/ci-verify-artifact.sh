#!/usr/bin/env bash
# ci-verify-artifact.sh — write and verify SHA-256 checksums for SwiftLM CI artifacts.
#
# Why this exists:
#   - Issue #281: `actions/download-artifact@v4` was observed exiting 0 without
#     populating `.build/release/SwiftLM`, and a partial or interrupted download can
#     leave truncated files that interfere with a retry or fallback release build.
#   - Follow-up to #283: `actions/download-artifact@v4` only warns on a digest mismatch
#     and still exits 0, so a completed download with corrupted content would pass
#     presence/size checks unless verified against checksums written by
#     `build_and_unit_test`.
#
# Usage:
#   ci-verify-artifact.sh --write-checksums <dir>
#   ci-verify-artifact.sh [--on-missing fail|retry|fallback] [--binary-only]
#                         [--download-ok true|false]
#                         [--verify-checksums --expected-checksums-sha256 <64-hex>]
#                         <dir>
#
# <dir> must be a .build/release directory: in verify mode it is deleted when
# verification fails. --download-ok false rejects whatever files are present, because
# a failed or unfinished download can leave truncated, non-empty files behind.

set -euo pipefail

MODE="verify"
ON_MISSING="fail"
ON_MISSING_SET="false"
BINARY_ONLY="false"
DOWNLOAD_OK="true"
DOWNLOAD_OK_SET="false"
VERIFY_CHECKSUMS="false"
EXPECTED_CHECKSUMS_SHA256=""
HAS_EXPECTED_CHECKSUMS_SHA256="false"
DIR=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --write-checksums)
            MODE="write"
            shift
            ;;
        --verify-checksums)
            VERIFY_CHECKSUMS="true"
            shift
            ;;
        --expected-checksums-sha256)
            if [ "$#" -lt 2 ]; then
                echo "::error::--expected-checksums-sha256 requires a 64-character lowercase hex value"
                exit 2
            fi
            EXPECTED_CHECKSUMS_SHA256="$2"
            HAS_EXPECTED_CHECKSUMS_SHA256="true"
            VERIFY_CHECKSUMS="true"
            shift 2
            ;;
        --on-missing)
            if [ "$#" -lt 2 ]; then
                echo "::error::--on-missing requires a value (fail|retry|fallback)"
                exit 2
            fi
            ON_MISSING="$2"
            ON_MISSING_SET="true"
            shift 2
            ;;
        --download-ok)
            if [ "$#" -lt 2 ]; then
                echo "::error::--download-ok requires a value (true|false)"
                exit 2
            fi
            DOWNLOAD_OK="$2"
            DOWNLOAD_OK_SET="true"
            shift 2
            ;;
        --binary-only)
            BINARY_ONLY="true"
            shift
            ;;
        -*)
            echo "::error::unknown option: $1"
            exit 2
            ;;
        *)
            if [ -n "$DIR" ]; then
                echo "::error::unexpected extra argument: $1"
                exit 2
            fi
            DIR="$1"
            shift
            ;;
    esac
done

is_sha256_hex() {
    local val="$1"
    if [ "${#val}" -ne 64 ]; then
        return 1
    fi
    case "$val" in
        *[!0123456789abcdef]*) return 1 ;;
        *) return 0 ;;
    esac
}

sha256_file() {
    local digest=""
    if command -v shasum >/dev/null 2>&1; then
        digest="$(shasum -a 256 "$1" | awk '{print $1}')"
    elif command -v sha256sum >/dev/null 2>&1; then
        digest="$(sha256sum "$1" | awk '{print $1}')"
    else
        echo "::error::neither shasum nor sha256sum is available" >&2
        return 1
    fi
    if ! is_sha256_hex "$digest"; then
        echo "::error::unexpected sha256 output for '$1': '$digest'" >&2
        return 1
    fi
    printf '%s\n' "$digest"
}

if [ "$MODE" = "write" ]; then
    if [ "$VERIFY_CHECKSUMS" = "true" ] || [ "$BINARY_ONLY" = "true" ] || [ "$ON_MISSING_SET" = "true" ] || [ "$DOWNLOAD_OK_SET" = "true" ]; then
        echo "::error::--write-checksums cannot be combined with verification options"
        exit 2
    fi
else
    if [ "$BINARY_ONLY" = "true" ] && [ "$VERIFY_CHECKSUMS" = "true" ]; then
        echo "::error::--verify-checksums cannot be combined with --binary-only"
        exit 2
    fi

    case "$ON_MISSING" in
        fail|retry|fallback) ;;
        *)
            echo "::error::invalid --on-missing mode: '$ON_MISSING' (expected fail|retry|fallback)"
            exit 2
            ;;
    esac

    case "$DOWNLOAD_OK" in
        true|false) ;;
        *)
            echo "::error::invalid --download-ok value: '$DOWNLOAD_OK' (expected true|false)"
            exit 2
            ;;
    esac

    if [ "$VERIFY_CHECKSUMS" = "true" ]; then
        if [ "$HAS_EXPECTED_CHECKSUMS_SHA256" != "true" ]; then
            echo "::error::--verify-checksums requires --expected-checksums-sha256 <64-hex>"
            exit 2
        fi
        if ! is_sha256_hex "$EXPECTED_CHECKSUMS_SHA256"; then
            echo "::error::invalid --expected-checksums-sha256 value: '$EXPECTED_CHECKSUMS_SHA256' (expected 64 lowercase hex characters)"
            exit 2
        fi
    fi
fi

# Strip trailing slashes while preserving "/" so unsafe paths are rejected cleanly.
while [ "${#DIR}" -gt 1 ] && [ "${DIR%/}" != "$DIR" ]; do
    DIR="${DIR%/}"
done

case "$DIR" in
    .build/release|*/.build/release) ;;
    *)
        echo "::error::refusing to verify or clean artifact directory (must end in .build/release): '$DIR'"
        exit 2
        ;;
esac

emit_output() {
    if [ -n "${GITHUB_OUTPUT:-}" ]; then
        echo "$1=$2" >> "$GITHUB_OUTPUT"
    fi
}

BIN_PATH="$DIR/SwiftLM"
METALLIB_PATH="$DIR/mlx.metallib"
SUM_FILE="$DIR/SHA256SUMS"

# Plain string accumulation (not a bash array) for macOS bash 3.2 compatibility under `set -u`.
missing=""
if [ ! -f "$BIN_PATH" ] || [ ! -s "$BIN_PATH" ]; then
    missing="$BIN_PATH"
fi
if [ "$BINARY_ONLY" != "true" ]; then
    if [ ! -f "$METALLIB_PATH" ] || [ ! -s "$METALLIB_PATH" ]; then
        if [ -n "$missing" ]; then
            missing="$missing, $METALLIB_PATH"
        else
            missing="$METALLIB_PATH"
        fi
    fi
fi

if [ "$MODE" = "write" ]; then
    if [ -n "$missing" ]; then
        echo "::error::cannot write artifact checksums; missing required file(s): $missing"
        exit 1
    fi
    bin_sha="$(sha256_file "$BIN_PATH")"
    metallib_sha="$(sha256_file "$METALLIB_PATH")"
    tmp_sum="$SUM_FILE.tmp.$$"
    trap 'rm -f "$tmp_sum"' EXIT
    printf '%s  SwiftLM\n%s  mlx.metallib\n' "$bin_sha" "$metallib_sha" > "$tmp_sum"
    mv -f "$tmp_sum" "$SUM_FILE"
    trap - EXIT
    manifest_sha="$(sha256_file "$SUM_FILE")"
    echo "Wrote $SUM_FILE (sha256: $manifest_sha):"
    cat "$SUM_FILE"
    emit_output checksums_sha256 "$manifest_sha"
    exit 0
fi

CHECKSUM_ERR=""
verify_checksums_file() {
    local manifest_actual=""
    local expected_bin=""
    local expected_metallib=""
    local seen_bin=0
    local seen_metallib=0
    local line=""
    local digest=""
    local rest=""
    local actual_bin=""
    local actual_metallib=""

    CHECKSUM_ERR=""

    if [ ! -f "$SUM_FILE" ] || [ ! -s "$SUM_FILE" ]; then
        CHECKSUM_ERR="missing checksum file: $SUM_FILE"
        return 1
    fi

    manifest_actual="$(sha256_file "$SUM_FILE")"
    if [ "$manifest_actual" != "$EXPECTED_CHECKSUMS_SHA256" ]; then
        CHECKSUM_ERR="checksum manifest mismatch: $SUM_FILE (expected $EXPECTED_CHECKSUMS_SHA256, got $manifest_actual)"
        return 1
    fi

    while IFS= read -r line || [ -n "$line" ]; do
        # Expect exact "<64 lowercase hex>  <filename>" (two spaces, matching shasum -a 256).
        digest="${line%%  *}"
        if [ "$digest" = "$line" ]; then
            CHECKSUM_ERR="malformed checksum entry in $SUM_FILE"
            return 1
        fi
        rest="${line#*  }"
        if ! is_sha256_hex "$digest"; then
            CHECKSUM_ERR="invalid sha256 digest in $SUM_FILE"
            return 1
        fi
        case "$rest" in
            SwiftLM)
                if [ "$seen_bin" -ne 0 ]; then
                    CHECKSUM_ERR="duplicate SwiftLM entry in $SUM_FILE"
                    return 1
                fi
                expected_bin="$digest"
                seen_bin=1
                ;;
            mlx.metallib)
                if [ "$seen_metallib" -ne 0 ]; then
                    CHECKSUM_ERR="duplicate mlx.metallib entry in $SUM_FILE"
                    return 1
                fi
                expected_metallib="$digest"
                seen_metallib=1
                ;;
            *)
                CHECKSUM_ERR="unexpected entry '$rest' in $SUM_FILE"
                return 1
                ;;
        esac
    done < "$SUM_FILE"

    if [ "$seen_bin" -ne 1 ] || [ "$seen_metallib" -ne 1 ]; then
        CHECKSUM_ERR="incomplete checksum file $SUM_FILE (expected SwiftLM and mlx.metallib)"
        return 1
    fi

    actual_bin="$(sha256_file "$BIN_PATH")"
    if [ "$actual_bin" != "$expected_bin" ]; then
        CHECKSUM_ERR="checksum mismatch: $BIN_PATH (expected $expected_bin, got $actual_bin)"
        return 1
    fi

    actual_metallib="$(sha256_file "$METALLIB_PATH")"
    if [ "$actual_metallib" != "$expected_metallib" ]; then
        CHECKSUM_ERR="checksum mismatch: $METALLIB_PATH (expected $expected_metallib, got $actual_metallib)"
        return 1
    fi

    return 0
}

reason=""
if [ -n "$missing" ]; then
    reason="missing: $missing"
fi
if [ "$DOWNLOAD_OK" != "true" ]; then
    reason="download step failed or did not finish${reason:+; $reason}"
fi
if [ -z "$reason" ] && [ "$VERIFY_CHECKSUMS" = "true" ]; then
    if ! verify_checksums_file; then
        reason="$CHECKSUM_ERR"
    fi
fi

if [ -z "$reason" ]; then
    chmod +x "$BIN_PATH"
    if [ "$BINARY_ONLY" = "true" ]; then
        ls -lh "$BIN_PATH"
    else
        ls -lh "$BIN_PATH" "$METALLIB_PATH"
        if [ "$VERIFY_CHECKSUMS" = "true" ]; then
            echo "Verified SHA-256 checksums against $SUM_FILE"
        fi
    fi
    file "$BIN_PATH" || true
    emit_output ready true
    exit 0
fi

if [ -d "$DIR" ]; then
    echo "Partial or invalid contents in $DIR before cleanup:"
    ls -la "$DIR" 2>/dev/null || true
fi

# Clean leftovers so a subsequent retry download or fallback release build starts clean.
rm -rf "$DIR"
emit_output ready false

case "$ON_MISSING" in
    retry)
        echo "::warning::swiftlm-architecture download did not produce required artifact file(s) ($reason); cleaned $DIR for retry"
        exit 0
        ;;
    fallback)
        echo "::warning::swiftlm-architecture download did not produce required artifact file(s) ($reason) after retry; cleaned $DIR before fallback build"
        exit 0
        ;;
    fail)
        if [ "$BINARY_ONLY" = "true" ]; then
            echo "::error::fallback release build did not produce $BIN_PATH ($reason)"
        else
            echo "::error::swiftlm-architecture download did not produce $BIN_PATH and $METALLIB_PATH ($reason). If the artifact expired (retention-days: 1), re-run build_and_unit_test."
        fi
        exit 1
        ;;
esac
