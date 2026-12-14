#!/usr/bin/env bash
# Quick tests of the installation (CPU, about 1 minute): data files, freeze, simulator with all teams, reach check, reward.
set -euo pipefail
source "$(dirname "$0")/common.sh"
need "$SIM_PY"
exec "$SIM_PY" "$REPO/tests/quick.py" 2> >(grep -v "robosuite \(WARNING\|INFO\)" >&2)
