#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build=$(cd -- "${WELVET_OPENCL_BUILD_DIR:-"$root/build"}" && pwd)
if [[ ! -f "$build/libwelvet_opencl.so" ]]; then
  printf 'Build the OpenCL shared library in %s first.\n' "$build" >&2
  exit 1
fi

cd -- "${W2A_ROOT:-"$root/../w2a"}"
CGO_ENABLED=1 CGO_LDFLAGS="\"-L$build\" -lwelvet_opencl" \
  LD_LIBRARY_PATH="$build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  WELVET_OPENCL_PRECISION=f64 go run "$root/tests/storage_parity.go" "$@"
