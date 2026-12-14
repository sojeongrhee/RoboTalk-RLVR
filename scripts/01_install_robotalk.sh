#!/usr/bin/env bash
# Clone RoboTalk at the pinned commit, unmodified, install it into the sim and train environments and download the kitchen assets
# (about 10 GB, about 23 GB unpacked).
# usage: scripts/01_install_robotalk.sh            ASSETS=0 skips the assets; CONNS=24 parallel connections per file
set -euo pipefail
source "$(dirname "$0")/common.sh"
need "$SIM_PY"
if [ ! -d "$ROBOTALK_ROOT" ]; then
  mkdir -p "$(dirname "$ROBOTALK_ROOT")"
  git clone "$ROBOTALK_URL" "$ROBOTALK_ROOT"
  git -C "$ROBOTALK_ROOT" checkout --quiet --detach "$ROBOTALK_COMMIT"
fi
[ "$(git -C "$ROBOTALK_ROOT" rev-parse HEAD)" = "$ROBOTALK_COMMIT" ] || die "$ROBOTALK_ROOT is not at $ROBOTALK_COMMIT"
[ -z "$(git -C "$ROBOTALK_ROOT" status --porcelain --untracked-files=no)" ] || die "$ROBOTALK_ROOT has local changes"
for name in sim train; do
  [ -x "$RLVR_ENVS/$name/bin/python" ] && uv pip install --python "$RLVR_ENVS/$name/bin/python" --no-deps -e "$ROBOTALK_ROOT"
done
[ -f "$ROBOTALK_ROOT/robocasa/macros_private.py" ] || (cd "$ROBOTALK_ROOT" && MUJOCO_GL=egl "$SIM_PY" -m robocasa.scripts.setup_macros)
[ "${ASSETS:-1}" = 0 ] || "$SIM_PY" "$REPO/scripts/download_assets.py" --conns "${CONNS:-24}"
echo "RoboTalk $ROBOTALK_COMMIT ready in $ROBOTALK_ROOT"
