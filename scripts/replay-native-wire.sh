#!/usr/bin/env bash
set -euo pipefail

tool=${WELVET_OPENCL_REPLAY_TOOL:?expected the real OpenCL wire executable}
case "${1:-}" in
  ''|--bench=*) ;;
  *) exec "$tool" "$@" ;;  # Metadata requests do not read stdin.
esac

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cat >"$tmp/request"
"$tool" "$@" <"$tmp/request" >"$tmp/first"
"$tool" "$@" <"$tmp/request" >"$tmp/second"

IFS= read -r -N 4 first <"$tmp/first"
IFS= read -r -N 4 second <"$tmp/second"
# The benchmark envelope is magic, timer fields, then the iteration count.
# Compare magic separately and leave the count and payload in the byte check.
case "$first" in
  WVB1) skip=12 ;;
  WVB2) skip=20 ;;
  *) skip=0 ;;
esac
if [[ "$first" != "$second" ]] || ! cmp -s -i "$skip" "$tmp/first" "$tmp/second"; then
  IFS= read -r -N 4 request <"$tmp/request"
  printf 'OpenCL replay mismatch for %s (response %s versus %s)\n' "$request" "$first" "$second" >&2
  exit 1
fi
cat "$tmp/first"
