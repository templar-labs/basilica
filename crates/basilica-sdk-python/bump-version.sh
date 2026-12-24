#!/bin/bash
# Bump the Python SDK version in lockstep across:
#   - pyproject.toml         (tplr-sdk, the real SDK distribution)
#   - Cargo.toml             (basilica-sdk-python crate)
#   - compat/pyproject.toml  (basilica-sdk transition metapackage: its version
#                             and its tplr-sdk==<version> pins)
# then verifies the result with check-version-lockstep.py.
set -euo pipefail

if [ -z "${1:-}" ]; then
  echo "Usage: ./bump-version.sh <version>"
  echo "Example: ./bump-version.sh 0.2.0"
  exit 1
fi

NEW_VERSION="$1"
if [[ ! "$NEW_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([a-z0-9.+-]*)?$ ]]; then
  echo "Error: '$NEW_VERSION' is not a version like 0.2.0" >&2
  exit 1
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Portable in-place edit (GNU and BSD sed disagree on -i).
replace() {
  local expr="$1" file="$2" tmp
  tmp="$(mktemp)"
  sed -E "$expr" "$file" >"$tmp"
  cat "$tmp" >"$file"
  rm -f "$tmp"
}

echo "Bumping Python SDK version to $NEW_VERSION..."

replace "s/^version = \".*\"/version = \"$NEW_VERSION\"/" "$SCRIPT_DIR/pyproject.toml"
echo "✓ Updated pyproject.toml (tplr-sdk)"

replace "s/^version = \".*\"/version = \"$NEW_VERSION\"/" "$SCRIPT_DIR/Cargo.toml"
echo "✓ Updated Cargo.toml"

replace "s/^version = \".*\"/version = \"$NEW_VERSION\"/; s/\"tplr-sdk(\[[a-z,]+\])?==[^\"]*\"/\"tplr-sdk\1==$NEW_VERSION\"/g" \
  "$SCRIPT_DIR/compat/pyproject.toml"
echo "✓ Updated compat/pyproject.toml (basilica-sdk -> tplr-sdk==$NEW_VERSION)"

python3 "$SCRIPT_DIR/check-version-lockstep.py" --expect "$NEW_VERSION"

echo ""
echo "Version bumped to $NEW_VERSION"
echo ""
echo "Next steps:"
echo "1. Update CHANGELOG.md with release notes for v$NEW_VERSION"
echo "2. Refresh the lockfile: (cd $SCRIPT_DIR && uv lock)"
echo "3. Review the changes: git diff"
echo "4. Commit: git commit -am \"chore(sdk-python): bump to v$NEW_VERSION\""
echo "5. Create tag: git tag basilica-sdk-python-v$NEW_VERSION"
echo "6. Push: git push origin main && git push origin basilica-sdk-python-v$NEW_VERSION"
