#!/usr/bin/env bash
# RL with verifier rewards: 90 updates of 8 start conditions x 8 rollouts from the sft15 adapter (2 GPUs).
# usage: scripts/20_train_rl.sh INIT_ADAPTER [OUT] [options]
#   INIT_ADAPTER  folder of the sft15 adapter (scripts/12_train_sft15.sh, or the released one)
#   OUT           default $RLVR_RUNS/rl; OUT/final_adapter is the result, OUT/checkpoints has one adapter every 10 updates
#   options       --resume OLD_OUT/checkpoints/update_NNNN   continue in a new OUT
#                 --updates 1 --conditions 2 --episodes 2     quick trial
# "touch OUT/STOP" stops after the running update and writes a checkpoint.
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || { sed -n 2,9p "$0"; exit 2; }
need "$SIM_PY"; need "$TRAIN_PY"; need "$VLLM_TRAIN_PY"
INIT=$1 OUT=$RLVR_RUNS/rl; shift
if [ $# -gt 0 ] && [[ $1 != --* ]]; then OUT=$1; shift; fi
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1} MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}   # the simulators render on the first GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
exec "$TRAIN_PY" -m robotalk_rlvr.train.run --config "$REPO/configs/rl.yaml" --init-adapter "$INIT" --out "$OUT" "$@"
