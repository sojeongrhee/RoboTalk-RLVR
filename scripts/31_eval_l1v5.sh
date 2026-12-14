#!/usr/bin/env bash
# L1-v5 evaluation: L0 plus the reach check on every pick and place. Starts only when the frozen rules, sets, cards and code are unchanged.
# usage: scripts/31_eval_l1v5.sh TEAM none|card ADAPTER [OUT] [options]
#   none|card  card: both agents read a card of their own robot and of the partner's
#   the rest   as in 30_eval_l0.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ $# -ge 3 ] || { sed -n 2,5p "$0"; exit 2; }
need "$SIM_PY"; need "$VLLM_EVAL_PY"
TEAM=$1 CARDS=$2 ADAPTER=$3; shift 3
case $CARDS in none) FLAG=() ;; card) FLAG=(--cards) ;; *) die "cards must be none or card" ;; esac
OUT=$RLVR_RUNS/eval/L1v5_${TEAM}_${CARDS}_$(date +%Y%m%d_%H%M%S)
if [ $# -gt 0 ] && [[ $1 != --* ]]; then OUT=$1; shift; fi
"$SIM_PY" -m robotalk_rlvr.evaluation.sets
exec "$SIM_PY" -m robotalk_rlvr.evaluation.run --config "$REPO/configs/eval_l1v5.yaml" --team "$TEAM" --adapter "$ADAPTER" --out "$OUT" ${FLAG[@]+"${FLAG[@]}"} "$@"
