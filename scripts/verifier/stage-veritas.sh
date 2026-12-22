#!/usr/bin/env bash
set -euo pipefail

# Stage the two Veritas binaries a verifier deployment needs from a directory
# produced by the Veritas release build (.github/workflows/veritas-release.yml):
#
#   <source-dir>/basilica-veritas-verifier
#   <source-dir>/basilica-veritas-executor
#   <source-dir>/SHA256SUMS
#
# SHA256SUMS must list exactly those two files, and every hash must match it and
# the pins below. SHA256SUMS travels with the binaries, so whoever can replace
# one can replace both; the pins are the independent check. They are empty until
# the first release, and staging fails until then. To pin a release, set both in
# a reviewed change from the checksums that the release run printed in its log.
#
# There is no download and no pinned public blob: the earlier public binaries
# lack the pinned-host-key and argv-only SSH fixes, so they are never staged.
#
# The staged layout is flat, under the names the verifier configuration uses:
#
#   <destination>/basilica-veritas-verifier   (the Veritas verifier)
#   <destination>/basilica-veritas-executor   (the Veritas executor)
#   <destination>/SHA256SUMS

VERIFIER=basilica-veritas-verifier
EXECUTOR=basilica-veritas-executor
VERIFIER_SHA256=""
EXECUTOR_SHA256=""

destination=""
source_dir=""

while (($#)); do
    case "$1" in
        --destination) destination="${2:?missing destination}"; shift 2 ;;
        --source-dir) source_dir="${2:?missing source directory}"; shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$destination" || -z "$source_dir" ]]; then
    echo "Usage: $0 --destination DIR --source-dir DIR" >&2
    echo "  DIR must hold $VERIFIER, $EXECUTOR and SHA256SUMS" >&2
    exit 2
fi

if [[ ! -d "$source_dir" ]]; then
    echo "Veritas source directory does not exist: $source_dir" >&2
    exit 1
fi

for pin in "$VERIFIER_SHA256" "$EXECUTOR_SHA256"; do
    if [[ ! "$pin" =~ ^[0-9a-f]{64}$ ]]; then
        echo "No Veritas release is pinned in $0: refusing to stage" >&2
        exit 1
    fi
done

hash_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}

verify_elf_amd64() {
    local magic machine size
    [[ -s "$1" ]] || { echo "Missing or empty Veritas binary: $1" >&2; return 1; }
    size="$(wc -c < "$1" | tr -d ' ')"
    magic="$(head -c 4 "$1" | od -An -t x1 | tr -d ' \n')"
    machine="$(dd if="$1" bs=1 skip=18 count=2 2>/dev/null | od -An -t x1 | tr -d ' \n')"
    if [[ "$size" -lt 65536 || "$magic" != 7f454c46 || "$machine" != 3e00 ]]; then
        echo "Veritas binary is not a complete x86-64 ELF file: $1" >&2
        return 1
    fi
}

# Print the hash SHA256SUMS records for a file name; fail unless the file has
# exactly one well-formed entry. Entries are "<64 hex>  <name>" (a "*" before the
# name marks binary mode and is accepted).
recorded_hash() {
    local name="$1" sums="$2" line hash entry count=0 found=""
    while IFS= read -r line || [[ -n "$line" ]]; do
        [[ -z "$line" ]] && continue
        if [[ ! "$line" =~ ^([0-9a-fA-F]{64})\ [\ \*]([A-Za-z0-9._-]+)$ ]]; then
            echo "Malformed SHA256SUMS line: $line" >&2
            return 1
        fi
        hash="${BASH_REMATCH[1]}"
        entry="${BASH_REMATCH[2]}"
        if [[ "$entry" != "$VERIFIER" && "$entry" != "$EXECUTOR" ]]; then
            echo "SHA256SUMS lists an unexpected file: $entry" >&2
            return 1
        fi
        if [[ "$entry" == "$name" ]]; then
            count=$((count + 1))
            found="$hash"
        fi
    done < "$sums"
    if [[ "$count" -ne 1 ]]; then
        echo "SHA256SUMS must list $name exactly once (found $count)" >&2
        return 1
    fi
    printf '%s\n' "$found" | tr 'A-F' 'a-f'
}

sums="$source_dir/SHA256SUMS"
if [[ ! -f "$sums" ]]; then
    echo "Missing SHA256SUMS in $source_dir" >&2
    exit 1
fi

mkdir -p "$destination"
staging="$(mktemp -d "$destination/.veritas-stage.XXXXXX")"
trap 'rm -rf "$staging"' EXIT

stage_one() {
    local name="$1" pinned="$2" expected actual source staged
    source="$source_dir/$name"
    staged="$staging/$name"
    if [[ ! -f "$source" ]]; then
        echo "Missing Veritas binary: $source" >&2
        return 1
    fi
    expected="$(recorded_hash "$name" "$sums")"
    cp "$source" "$staged"
    verify_elf_amd64 "$staged"
    actual="$(hash_file "$staged")"
    if [[ "$actual" != "$expected" ]]; then
        echo "SHA-256 mismatch for $name: SHA256SUMS records $expected, file is $actual" >&2
        return 1
    fi
    if [[ "$actual" != "$pinned" ]]; then
        echo "SHA-256 mismatch for $name: the pinned release is $pinned, file is $actual" >&2
        return 1
    fi
    chmod 755 "$staged"
}

# Verify both before anything reaches the destination
stage_one "$EXECUTOR" "$EXECUTOR_SHA256"
stage_one "$VERIFIER" "$VERIFIER_SHA256"

mkdir -p "$destination"
mv -f "$staging/$EXECUTOR" "$destination/$EXECUTOR"
mv -f "$staging/$VERIFIER" "$destination/$VERIFIER"
cp "$sums" "$destination/SHA256SUMS"
echo "Staged Veritas binaries in $destination"
