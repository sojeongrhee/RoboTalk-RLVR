#!/usr/bin/env bash
# Print strict / goal, deadlock / budget and the refused reach checks per robot of finished evaluations.
# usage: scripts/40_summarize.sh RUN [RUN ...]      (default: every run in $RLVR_RUNS/eval)
set -euo pipefail
source "$(dirname "$0")/common.sh"
need "$SIM_PY"
if [ $# -eq 0 ]; then
  for f in "$RLVR_RUNS"/eval/*/summary.json; do [ -f "$f" ] && set -- "$@" "$(dirname "$f")"; done
  [ $# -gt 0 ] || die "no finished evaluation in $RLVR_RUNS/eval"
fi
exec "$SIM_PY" -m robotalk_rlvr.evaluation.summary "$@"
