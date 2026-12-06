#!/usr/bin/env bash
# Publish a GitHub source release, optionally with a Linux x86_64 package.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"

usage() {
  cat <<'HELP'
Usage: ./release.sh [options]
  --source-only  Publish the source tag and GitHub Release (default)
  --package      Also build, test and attach Linux x86_64 shared/static libraries
  --plan         Print the version and planned actions; make no changes
  --dry-run      Prepare notes and any package; do not tag, push or publish
  --draft        Create a draft GitHub Release
  -h, --help     Show this help

Commit release changes before publishing. The script never moves a tag,
force-pushes, or modifies a sibling checkout. Outputs are under build-release/.
For non-system headers set OpenCL_INCLUDE_DIR; to override the runtime driver
in the smoke tests set WELVET_OPENCL_DRIVER_LIBRARY (legacy: OpenCL_LIBRARY).
HELP
}

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || fail "Missing command: $1"; }

package=0 plan=0 dry_run=0 draft=0
for arg in "$@"; do
  case "$arg" in
    --source-only) package=0 ;;
    --package) package=1 ;;
    --plan) plan=1 ;;
    --dry-run) dry_run=1 ;;
    --draft) draft=1 ;;
    -h|--help) usage; exit 0 ;;
    *) fail "Unknown option: $arg (see --help)" ;;
  esac
done

need git
version=$(awk '$1 == "project(welvet_opencl" && $2 == "VERSION" {print $3}' CMakeLists.txt)
[[ "$version" =~ ^[0-9]+(\.[0-9]+){1,3}$ ]] || fail "Missing or invalid CMake version"
readme_version=$(awk -F '`' '/^[|] \*\*Version\*\* [|]/ {print $2}' README.md)
[[ "$version" == "$readme_version" ]] || fail "CMake and README versions must agree"
tag="v$version"
branch=$(git symbolic-ref --quiet --short HEAD) || fail "Check out a branch before releasing"
commit=$(git rev-parse HEAD)
remote=$(git remote get-url origin)
if [[ "$remote" =~ ^(https://github\.com/|git@github\.com:|ssh://git@github\.com/)([A-Za-z0-9_-]+/welvet\.opencl)(\.git)?/?$ ]]; then
  repo=${BASH_REMATCH[2]}
else
  fail "origin must point to a GitHub welvet.opencl repository"
fi

kind=source-only
if (( package )); then kind="source + Linux x86_64 package"; fi
printf 'welvet.opencl %s (%s)\nGitHub: %s\nBranch: %s\nCommit: %s\n' "$tag" "$kind" "$repo" "$branch" "$commit"
if (( plan )); then
  if (( package )); then printf '%s\n' 'Build shared/static libraries, run GPU smoke, archive and checksum.'; fi
  printf '%s\n' 'Publish by pushing the branch and an immutable tag, then creating the GitHub Release.'
  exit 0
fi

dirty=false
if [[ -n "$(git status --porcelain)" ]]; then dirty=true; fi
local_tag=$(git rev-parse --verify --quiet "refs/tags/$tag^{commit}" || true)
if (( ! dry_run )); then
  [[ "$dirty" == false ]] || fail "Commit release changes before publishing"
  [[ -z "$local_tag" || "$local_tag" == "$commit" ]] || fail "$tag already points to another commit"
  need gh
  gh api user --jq .login >/dev/null || fail "GitHub authentication failed; run gh auth login"
  push_url=$(git remote get-url --push origin)
  [[ "$push_url" == "$remote" ]] || fail "origin fetch and push URLs differ"
  tags=$(git ls-remote origin "refs/tags/$tag" "refs/tags/$tag^{}")
  remote_tag=$(awk -v ref="refs/tags/$tag" '$2 == ref {direct=$1} $2 == ref "^{}" {peeled=$1}
    END {print (peeled ? peeled : direct)}' <<<"$tags")
  [[ -z "$remote_tag" || "$remote_tag" == "$commit" ]] || fail "Remote $tag already points to another commit"
  if [[ -n "$remote_tag" ]] && url=$(gh release view "$tag" --repo "$repo" --json url --jq .url); then
    printf 'Release already exists: %s\n' "$url"
    exit 0
  fi
fi

build="$root/build-release"
dist="$build/dist"
mkdir -p -- "$dist"
notes="$dist/release-$tag.md"
assets=()
if (( package )); then
  [[ "$(uname -s)/$(uname -m)" == Linux/x86_64 ]] || fail "--package requires Linux x86_64"
  for cmd in cmake ctest tar sha256sum; do need "$cmd"; done
  stage=$(mktemp -d "$build/stage.XXXXXXXX")
  trap 'rm -rf -- "$stage"' EXIT
  name="welvet-opencl-$tag-linux-x86_64"
  prefix="$stage/$name"
  sdk_args=()
  if [[ -n "${OpenCL_INCLUDE_DIR:-}" ]]; then sdk_args+=("-DOpenCL_INCLUDE_DIR=$OpenCL_INCLUDE_DIR"); fi
  if [[ -n "${OpenCL_LIBRARY:-}" && -z "${WELVET_OPENCL_DRIVER_LIBRARY:-}" ]]; then
    export WELVET_OPENCL_DRIVER_LIBRARY="$OpenCL_LIBRARY"
  fi
  for variant in shared static; do
    enabled=OFF
    if [[ "$variant" == shared ]]; then enabled=ON; fi
    cmake -S "$root" -B "$build/$variant" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_BINDIR=bin -DBUILD_TESTING=ON \
      -DWELVET_BUILD_SHARED="$enabled" -DWELVET_BUILD_TOOLS="$enabled" -DWELVET_BUILD_EXAMPLES="$enabled" \
      "${sdk_args[@]}"
    cmake --build "$build/$variant" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
    cmake --install "$build/$variant" --prefix "$prefix"
  done
  ctest --test-dir "$build/shared" -C Release --output-on-failure
  [[ "$(env -u LD_LIBRARY_PATH "$prefix/bin/welvet_dense_fwd" --version)" == "$version" ]] ||
    fail "Installed CLI version does not match $tag"
  identity=$(env -u LD_LIBRARY_PATH "$prefix/bin/welvet_dense_fwd" --identity)
  [[ "$identity" == opencl:*:gpu=* ]] || fail "Installed CLI did not select an OpenCL GPU"
  mkdir -p -- "$prefix/docs"
  cp -- README.md LICENSE "$prefix/"
  cp -- docs/MODEL_ABI.md docs/TRAINING_PARITY.md "$prefix/docs/"
  printf 'engine=welvet.opencl\nversion=%s\nmodel_abi=1\nsource_commit=%s\nsource_dirty=%s\nvalidated_device=%s\n' \
    "$version" "$commit" "$dirty" "$identity" > "$prefix/MANIFEST.txt"
  tar -czf "$dist/$name.tar.gz" -C "$stage" "$name"
  (cd -- "$dist" && sha256sum "$name.tar.gz" > "$name.sha256")
  assets=("$dist/$name.tar.gz" "$dist/$name.sha256")
fi

cat > "$notes" <<NOTES
## Welvet OpenCL $tag

- Independent OpenCL GPU backend for Welvet. No CUDA runtime or CPU fallback.
- All 29 named training modes verified against Go on FP64 arithmetic fixtures covering 23 tracked layers and every applicable FormatNone weight dtype. GDN is Float32-only and Softmax has no weights.
- All seven Parallel combine rules verified in the native training fixtures for each mode.
- Model-session C ABI 1 and a standalone CLI. Full CUDA parity, Go-native routing, and broader FP32 and vendor validation remain open.

See the [training matrix](https://github.com/$repo/blob/$tag/docs/TRAINING_PARITY.md) and [build instructions](https://github.com/$repo/blob/$tag/README.md#build--validate). You'll need an OpenCL loader and a GPU driver exposing OpenCL 1.2 or newer.
NOTES
if (( package )); then
  printf '\nLinux x86_64 package: `%s.tar.gz` (shared/static libraries, headers and CLI). Verify with `sha256sum -c %s.sha256`.\n' \
    "$name" "$name" >> "$notes"
fi
printf 'Prepared: %s\n' "$notes" "${assets[@]}"
if (( dry_run )); then exit 0; fi

[[ "$(git rev-parse HEAD)" == "$commit" && "$(git symbolic-ref --short HEAD)" == "$branch" &&
   -z "$(git status --porcelain)" ]] || fail "Source changed during release preparation"
ref="refs/tags/$tag"
if [[ -z "$local_tag" && -z "$remote_tag" ]]; then
  git tag -a "$tag" "$commit" -m "welvet.opencl $tag"
fi
push_refs=("$commit:refs/heads/$branch")
if [[ -z "$remote_tag" ]]; then push_refs+=("$ref:$ref"); fi
git push --atomic origin "${push_refs[@]}"

release_args=("$tag" --repo "$repo" --verify-tag --title "welvet.opencl $tag" --notes-file "$notes")
if (( draft )); then release_args+=(--draft); fi
gh release create "${release_args[@]}" "${assets[@]}"
