#!/usr/bin/env bash
# Video of one evaluated episode (CPU, no model): the recorded calls run again in the simulator, one fixed outside camera, captions.
# The replay must give the recorded verdicts, otherwise no video is made. OUT/demo_manifest.json lists every video with both results.
# usage: scripts/50_make_demo.sh EPISODE [OUT]
#   EPISODE  an episode folder of an evaluation, e.g. runs/eval/L0_AB_.../episodes/g000_a0/e0
#   OUT      default: $RLVR_RUNS/demo
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || { sed -n 2,7p "$0"; exit 2; }
need "$SIM_PY"
exec "$SIM_PY" -m robotalk_rlvr.demo.make "$1" --out "${2:-$RLVR_RUNS/demo}" --config "$REPO/configs/demo.yaml"
