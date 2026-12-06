#!/usr/bin/env bash
# Build Linux/Android native libraries and optionally install the Go artifacts.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'HELP'
Usage: bash scripts/build_native.sh [linux|x86|x86_64|arm64-v8a|android|all] [--install-go]
  linux                          Linux x86_64 (native host build)
  x86, x86_64, arm64-v8a         Android ABI (arm64 is accepted as an alias)
  android                        All three Android ABIs
  all                            Linux and Android (default)
  --install-go                   Install all libraries, a C header and checksums

Environment:
  ANDROID_NDK / ANDROID_NDK_HOME / ANDROID_NDK_ROOT  NDK root (or discover in SDK)
  ANDROID_HOME / ANDROID_SDK_ROOT                    SDK root (default ~/Android/Sdk)
  ANDROID_PLATFORM                                  Minimum Android API (default android-28)
  LINUX_BUILD_DIR                                   Default: build-native-linux
  BUILD_DIR_PREFIX                                  Android builds: <prefix>-<abi> (default build-android)
  CMAKE_BUILD_PARALLEL_LEVEL                         Default: 4
  WELVET_GO_ROOT                                    Go checkout (default ../welvet)
HELP
}

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }

target=
install_go=false
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage; exit 0 ;;
    --install-go) install_go=true ;;
    linux|x86|x86_64|arm64|arm64-v8a|android|all)
      [[ -z "$target" ]] || fail 'Specify only one build target'
      target="$arg"
      ;;
    *) fail "Unknown argument: $arg (see --help)" ;;
  esac
done
target="${target:-all}"

linux=false
abis=()
case "$target" in
  linux) linux=true ;;
  x86|x86_64|arm64-v8a) abis=("$target") ;;
  arm64) abis=(arm64-v8a) ;;
  android) abis=(x86 x86_64 arm64-v8a) ;;
  all) linux=true; abis=(x86 x86_64 arm64-v8a) ;;
esac

go_root="${WELVET_GO_ROOT:-$root/../welvet}"
if "$install_go"; then
  [[ "$target" == all ]] || fail '--install-go needs all targets'
  [[ -f "$go_root/go.mod" ]] || fail "No Go module at $go_root"
fi

linux_build="${LINUX_BUILD_DIR:-$root/build-native-linux}"
android_prefix="${BUILD_DIR_PREFIX:-$root/build-android}"
android_platform="${ANDROID_PLATFORM:-android-28}"
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"

if ((${#abis[@]})); then
  ndk="${ANDROID_NDK:-${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}}"
  if [[ -z "$ndk" ]]; then
    sdk="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
    while IFS= read -r candidate; do
      if [[ -f "$candidate/build/cmake/android.toolchain.cmake" ]]; then
        ndk="$candidate"
        break
      fi
    done < <(printf '%s\n' "$sdk"/ndk/* | sort -Vr)
  fi
  toolchain="$ndk/build/cmake/android.toolchain.cmake"
  [[ -n "$ndk" && -f "$toolchain" ]] || fail 'Android NDK not found; set ANDROID_NDK'
  [[ "$android_platform" =~ ^android-[1-9][0-9]*$ ]] ||
    fail 'ANDROID_PLATFORM must be android-<API level>'
fi

build() {
  local dir="$1"; shift
  cmake -S "$root" -B "$dir" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_LIBDIR=lib -DWELVET_BUILD_SHARED=ON -DWELVET_BUILD_EXAMPLES=ON "$@"
  cmake --build "$dir" --config Release --parallel "$jobs"
}

if "$linux"; then
  [[ "$(uname -s)/$(uname -m)" == Linux/x86_64 ]] || fail 'Linux build requires a Linux x86_64 host'
  build "$linux_build" -DWELVET_BUILD_TOOLS=ON -DBUILD_TESTING=ON
fi
for abi in "${abis[@]}"; do
  build "$android_prefix-$abi" -DCMAKE_TOOLCHAIN_FILE="$toolchain" \
    -DANDROID_ABI="$abi" -DANDROID_PLATFORM="$android_platform" -DANDROID_STL=c++_static \
    -DWELVET_BUILD_TOOLS=OFF -DBUILD_TESTING=OFF
done

if "$install_go"; then
  destination="$go_root/native/opencl"
  version="$(awk '$1 == "project(welvet_opencl" && $2 == "VERSION" {print $3}' "$root/CMakeLists.txt")"
  [[ -n "$version" ]] || fail 'Cannot determine Welvet OpenCL version'
  stage="$(mktemp -d)"
  trap 'rm -rf -- "$stage"' EXIT

  platforms=(linux_x86_64 android_x86 android_x86_64 android_arm64-v8a)
  builds=("$linux_build" "$android_prefix-x86" "$android_prefix-x86_64" "$android_prefix-arm64-v8a")
  library=libwelvet_opencl.so
  header=include/welvet_opencl.h
  for i in "${!platforms[@]}"; do
    platform="${platforms[$i]}"
    cmake --install "${builds[$i]}" --config Release --strip --prefix "$stage/$platform"
    (cd -- "$stage/$platform/lib" && sha256sum "$library") > "$stage/$platform/SHA256SUMS"
  done
  install -Dm644 "$stage/linux_x86_64/include/welvet_c.h" "$stage/$header"
  (
    cd -- "$stage"
    printf 'engine=welvet.opencl\nversion=%s\nmodel_abi=1\n' "$version"
    (IFS=,; printf 'platforms=%s\n' "${platforms[*]}")
    printf 'android_min_sdk=%s\n' "${android_platform#android-}"
    sha256sum "$header"
    for platform in "${platforms[@]}"; do
      # Use the final relative path, not the staging layout.
      read -r hash _ < "$platform/SHA256SUMS"
      printf '%s  %s/%s\n' "$hash" "$platform" "$library"
    done
  ) > "$stage/MANIFEST.txt"

  install -Dm644 "$stage/$header" "$destination/$header"
  for platform in "${platforms[@]}"; do
    install -Dm644 "$stage/$platform/lib/$library" "$destination/$platform/$library"
    install -Dm644 "$stage/$platform/SHA256SUMS" "$destination/$platform/SHA256SUMS"
  done
  install -Dm644 "$stage/MANIFEST.txt" "$destination/MANIFEST.txt"
  printf 'Installed OpenCL artifacts in %s\n' "$destination"
fi
