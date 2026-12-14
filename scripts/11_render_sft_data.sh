#!/usr/bin/env bash
# Build the training layout of the sft15 trajectories in $RLVR_DATASET.
# usage: scripts/11_render_sft_data.sh [published|render] [options]
#   published  (default) the images of the official dataset; the released sft15 adapter was trained on them. Seconds, CPU.
#   render     replay every trajectory in the simulator and render all images again ($RLVR_DATASET-rendered). Needs the dataset part "raw".
#              options: --workers N, --only task/traj_000001,task/traj_000002
# Most rendered images equal the published ones, but not all: see "Data and SFT" in README.md.
set -euo pipefail
source "$(dirname "$0")/common.sh"
need "$SIM_PY"
MODE=${1:-published}; [ $# -eq 0 ] || shift
case $MODE in
  published) exec "$SIM_PY" -m robotalk_rlvr.sft.layout --hf-dir "$RLVR_DATA/hf" --out "$RLVR_DATASET" "$@" ;;
  render) exec "$SIM_PY" -m robotalk_rlvr.sft.render --hf-dir "$RLVR_DATA/hf" --out "$RLVR_DATASET-rendered" "$@" ;;
  *) die "unknown mode $MODE" ;;
esac
