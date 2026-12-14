#!/usr/bin/env bash
# Create the four virtual environments with pinned versions:
#   sim         Python 3.11  simulator (MuJoCo 3.3.1, robosuite fork), evaluation client
#   train       Python 3.11  SFT and RL training (torch 2.7.1+cu128, transformers 4.57.6, peft 0.19.1)
#   vllm_train  Python 3.12  inference server of the RL rollouts (vLLM 0.30.0, torch 2.13.0)
#   vllm_eval   Python 3.12  inference server of the evaluations (vLLM 0.27.1, torch 2.13.0)
# Evaluation needs sim and vllm_eval only.
# Needs: Linux x86_64, uv, git, a C compiler with the kernel headers (linux-libc-dev; evdev is compiled), NVIDIA driver 580 or newer.
# usage: scripts/00_setup_env.sh [sim|train|vllm_train|vllm_eval ...]      (default: all)
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ "$(uname -sm)" = "Linux x86_64" ] || die "Linux x86_64 is required"
command -v uv > /dev/null || die "uv is required: https://docs.astral.sh/uv/getting-started/installation/"
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,driver_version --format=csv || echo "no NVIDIA driver found: only CPU steps will work"
mkdir -p "$RLVR_ENVS"
make_env() {  # NAME PYTHON
  local dir=$RLVR_ENVS/$1
  [ -x "$dir/bin/python" ] || uv venv --python "$2" "$dir"
  uv pip install --python "$dir/bin/python" --index-strategy unsafe-best-match -r "$REPO/requirements/$1.txt"
  uv pip check --python "$dir/bin/python"
}
for name in ${@:-sim train vllm_train vllm_eval}; do
  case $name in
    sim) make_env sim 3.11.14 ;;
    train) make_env train 3.11.14 ;;
    vllm_train|vllm_eval) make_env "$name" 3.12 ;;
    *) die "unknown environment $name" ;;
  esac
done
echo "environments ready in $RLVR_ENVS"
