#!/usr/bin/env bash
# ci-verify-artifact.sh — verify downloaded (or fallback-built) SwiftLM CI artifacts.
#
# Why this exists (issue #281): `actions/download-artifact@v4` was observed exiting 0
# without populating `.build/release/SwiftLM`, which surfaced later as a misleading
# `chmod: .build/release/SwiftLM: No such file or directory` failure. A partial
# download can also leave `.build/release/` missing `mlx.metallib` or containing
# leftover files that interfere with a retry or fallback release build.
#
# Usage:
#   ci-verify-artifact.sh [--on-missing fail|retry|fallback] [--binary-only] <dir>

set -euo pipefail

ON_MISSING="fail"
BINARY_ONLY="false"
DIR=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --on-missing)
            if [ "$#" -lt 2 ]; then
                echo "::error::--on-missing requires a value (fail|retry|fallback)"
                exit 2
            fi
            ON_MISSING="$2"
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

case "$ON_MISSING" in
    fail|retry|fallback) ;;
    *)
        echo "::error::invalid --on-missing mode: '$ON_MISSING' (expected fail|retry|fallback)"
        exit 2
        ;;
esac

# Strip trailing slashes while preserving "/" so unsafe paths are rejected cleanly.
while [ "${#DIR}" -gt 1 ] && [ "${DIR%/}" != "$DIR" ]; do
    DIR="${DIR%/}"
done

case "$DIR" in
    ""|"/"|"."|"..")
        echo "::error::refusing to verify or clean unsafe artifact directory: '$DIR'"
        exit 2
        ;;
esac

emit_output() {
    if [ -n "${GITHUB_OUTPUT:-}" ]; then
        echo "ready=$1" >> "$GITHUB_OUTPUT"
    fi
}

BIN_PATH="$DIR/SwiftLM"
METALLIB_PATH="$DIR/mlx.metallib"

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

if [ -z "$missing" ]; then
    chmod +x "$BIN_PATH"
    if [ "$BINARY_ONLY" = "true" ]; then
        ls -lh "$BIN_PATH"
    else
        ls -lh "$BIN_PATH" "$METALLIB_PATH"
    fi
    file "$BIN_PATH" || true
    emit_output true
    exit 0
fi

if [ -d "$DIR" ]; then
    echo "Partial or empty contents in $DIR before cleanup:"
    ls -la "$DIR" 2>/dev/null || true
fi

# Clean leftovers so a subsequent retry download or fallback release build starts clean.
rm -rf "$DIR"
emit_output false

case "$ON_MISSING" in
    retry)
        echo "::warning::swiftlm-architecture download did not produce required artifact file(s) ($missing); cleaned $DIR for retry"
        exit 0
        ;;
    fallback)
        echo "::warning::swiftlm-architecture download did not produce required artifact file(s) ($missing) after retry; cleaned $DIR before fallback build"
        exit 0
        ;;
    fail)
        if [ "$BINARY_ONLY" = "true" ]; then
            echo "::error::fallback release build did not produce $BIN_PATH (missing: $missing)"
        else
            echo "::error::swiftlm-architecture download did not produce $BIN_PATH and $METALLIB_PATH (missing: $missing). If the artifact expired (retention-days: 1), re-run build_and_unit_test."
        fi
        exit 1
        ;;
esac
