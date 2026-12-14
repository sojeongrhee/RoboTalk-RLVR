#!/usr/bin/env bash
# Select the 615 sft15 demonstrations again and compare with data/sft15_ids.json (CPU, about 1 minute). Needs the dataset part "raw".
# usage: scripts/10_select_sft15.sh [OUT.json]
set -euo pipefail
source "$(dirname "$0")/common.sh"
need "$SIM_PY"
exec "$SIM_PY" -m robotalk_rlvr.sft.select --hf-dir "$RLVR_DATA/hf" --out "${1:-$RLVR_DATA/sft15_ids.json}"
