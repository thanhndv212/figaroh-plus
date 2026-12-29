#!/usr/bin/env bash
# Print docs_only=true when every file changed between two commits is Markdown
# that no test reads, docs_only=false otherwise.
#
# Deleted and renamed files count as code, because a build or a page may need
# them. tests/unit/test_public_api.py reads docs/source/api/stability.md.
set -euo pipefail

changes=$(git diff --name-status --no-renames "$1" "$2")
docs_only=true
[ -n "$changes" ] || docs_only=false
while IFS=$'\t' read -r status path; do
  case "$path" in
    docs/source/api/stability.md | src/* | tests/* | ci/*) docs_only=false ;;
    *.md) [[ "$status" == [AM] ]] || docs_only=false ;;
    *) docs_only=false ;;
  esac
done <<< "$changes"

printf '%s\n' "$changes" >&2
echo "docs_only=$docs_only"
