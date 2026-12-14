#!/usr/bin/env bash
# Download the base model and the parts of the official RoboTalk dataset that are needed, all at fixed revisions.
#   model     Qwen/Qwen3-VL-8B-Instruct                                                                       about 17 GB
#   raw       raw/<task>/<trajectory>.json of the 1376 trajectories the sft15 selection chooses from
#   media     media_archives/<task>__<trajectory>.tar of the 615 sft15 trajectories (published observation images)
#   parquet   data/trajectories.parquet (read by RoboTalk's layout builder)
# Evaluation needs only the model.
# usage: scripts/02_download_data.sh [model] [raw] [media]          (default: all)
set -euo pipefail
source "$(dirname "$0")/common.sh"
need "$SIM_PY"
for part in ${@:-model raw media}; do
  case $part in
    model) "$SIM_PY" -m robotalk_rlvr.sft.download model --repo "$BASE_MODEL" --revision "$BASE_REVISION" ;;
    raw|media) "$SIM_PY" -m robotalk_rlvr.sft.download "$part" --repo "$DATASET" --revision "$DATASET_REVISION" --out "$RLVR_DATA/hf" ;;
    *) die "unknown part $part" ;;
  esac
done
