#!/usr/bin/env bash
# Supervised training of the sft15 adapter from Qwen3-VL-8B-Instruct with RoboTalk's unmodified trainer (2 GPUs).
# usage: scripts/12_train_sft15.sh [OUT] [--dry-run]          default OUT: $RLVR_RUNS/sft15; the adapter is OUT itself
# RLVR_SFT_LAYOUT: another layout than $RLVR_DATASET, e.g. $RLVR_DATASET-rendered
# If the first start hangs right after "Starting trainer.train()" without a step, stop it and start again with a new OUT.
set -euo pipefail
source "$(dirname "$0")/common.sh"
need "$TRAIN_PY"
OUT=$RLVR_RUNS/sft15
if [ $# -gt 0 ] && [[ $1 != --* ]]; then OUT=$1; shift; fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
exec "$TRAIN_PY" -m robotalk_rlvr.sft.train --config "$REPO/configs/sft15.yaml" --data "${RLVR_SFT_LAYOUT:-$RLVR_DATASET}" --out "$OUT" "$@"
