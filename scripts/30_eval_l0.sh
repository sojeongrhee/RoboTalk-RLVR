#!/usr/bin/env bash
# L0 evaluation on the held-out scenes: RoboTalk's simulator and rules, robots of the team, no reach check.
# usage: scripts/30_eval_l0.sh TEAM ADAPTER [OUT] [options]
#   TEAM     AA (100 episodes), AB (200), AC (200)
#   ADAPTER  a folder, a Hugging Face repository with subfolder (owner/name/rl), or "base"
#   OUT      default: $RLVR_RUNS/eval/L0_<TEAM>_<time>
#   options  --episodes N, --workers N, --gpu N, --port N, --kv-gib N
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ $# -ge 2 ] || { sed -n 2,7p "$0"; exit 2; }
need "$SIM_PY"; need "$VLLM_EVAL_PY"
TEAM=$1 ADAPTER=$2; shift 2
OUT=$RLVR_RUNS/eval/L0_${TEAM}_$(date +%Y%m%d_%H%M%S)
if [ $# -gt 0 ] && [[ $1 != --* ]]; then OUT=$1; shift; fi
exec "$SIM_PY" -m robotalk_rlvr.evaluation.run --config "$REPO/configs/eval_l0.yaml" --team "$TEAM" --adapter "$ADAPTER" --out "$OUT" "$@"
