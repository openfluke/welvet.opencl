#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
local_credit='Tween(Alt|Chain|Split)?Train|Proxy(Volume)?Train|ParallelPolyTrain'
line='Step(BP|Tween(Alt|Chain|Split)?|Proxy)Train'
mesh='Mesh(BP|Tween(Chain)?)Train|MeshSplitModes'
cameral='CameralTrain|CamSync'
normalbp='NormalBP(Edges)?'

suite=${1:-all}
if (( $# > 0 )); then shift; fi
case "$suite" in
  all) cases="$normalbp|$local_credit|$line|$mesh|$cameral" ;;
  normalbp) cases=$normalbp ;;
  local) cases=$local_credit ;;
  line) cases=$line ;;
  mesh) cases=$mesh ;;
  cameral) cases=$cameral ;;
  *) printf 'Usage: %s [all|normalbp|local|line|mesh|cameral] [go test flags]\n' "$0" >&2; exit 2 ;;
esac
exec "$root/scripts/test-w2a.sh" -run "^TestGoVCuda($cases)$" "$@"
