#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
tool=${WELVET_OPENCL_DENSE_FWD:-"$root/build/welvet_dense_fwd"}
case "$tool" in
  /*) ;;
  *) tool="$PWD/$tool" ;;
esac
if [[ ! -x "$tool" ]]; then
  printf 'Missing OpenCL wire tool: %s\n' "$tool" >&2
  exit 1
fi

identity=$("$tool" --identity)
if [[ "$identity" != opencl:*:gpu=* ]]; then
  printf 'Expected an OpenCL GPU, got: %s\n' "$identity" >&2
  exit 1
fi
printf '%s\n' "$identity"

case "${WELVET_OPENCL_WIRE_REPLAY:-0}" in
  0) ;;
  1)
    export WELVET_OPENCL_REPLAY_TOOL="$tool"
    tool="$root/scripts/replay-native-wire.sh"
    ;;
  *) printf 'WELVET_OPENCL_WIRE_REPLAY must be 0 or 1\n' >&2; exit 2 ;;
esac

# Reuse the CUDA suite's binary protocol, not the CUDA implementation. Keep the
# separate Go native CUDA routing tests out of this check.
cd -- "${W2A_ROOT:-"$root/../w2a"}"
WELVET_CUDA_DENSE_FWD="$tool" WELVET_CUDA_BENCH_ITERS="${WELVET_CUDA_BENCH_ITERS:-1}" \
  WELVET_OPENCL_WIRE_BENCH_MAX="${WELVET_OPENCL_WIRE_BENCH_MAX:-1}" \
  go test ./tests/go_v_cuda \
  -run '^TestGoVCuda' -count=1 -timeout 2h "$@"
