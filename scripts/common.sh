# Shared settings, sourced by every script. Each variable can be set by the caller.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export RLVR_ENVS=${RLVR_ENVS:-$REPO/envs}                                   # virtual environments
export ROBOTALK_ROOT=${ROBOTALK_ROOT:-$REPO/third_party/robotalk}             # the unmodified RoboTalk checkout
export RLVR_DATA=${RLVR_DATA:-$REPO/datasets}                               # downloaded and generated training data
export RLVR_DATASET=${RLVR_DATASET:-$RLVR_DATA/robotalk_rendered}          # training layout of the sft15 trajectories
export RLVR_RUNS=${RLVR_RUNS:-$REPO/runs}                                   # training runs and evaluation results
export HF_HOME=${HF_HOME:-$REPO/.cache/huggingface}                           # model cache
export UV_CACHE_DIR=${UV_CACHE_DIR:-$REPO/.cache/uv}
export RLVR_CACHE=${RLVR_CACHE:-$REPO/.cache}                                  # compiled kernels of vLLM
export PYTHONPATH=$REPO:$ROBOTALK_ROOT PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# float32 matrix products in TF32, as in all our training runs and evaluations.
# Reported results use ptxas 13.1 (TRITON_PTXAS_PATH); see "Reproducing the numbers" in README.md.
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=${TORCH_ALLOW_TF32_CUBLAS_OVERRIDE:-1}

ROBOTALK_URL=https://github.com/DorianAtSchool/robotalk
ROBOTALK_COMMIT=f853248dfdadd1bb09639c528ad65ecfda26adb9
DATASET=DorianAtSchool/RoboTalk
DATASET_REVISION=v1.0
BASE_MODEL=Qwen/Qwen3-VL-8B-Instruct
BASE_REVISION=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b

SIM_PY=$RLVR_ENVS/sim/bin/python
TRAIN_PY=$RLVR_ENVS/train/bin/python
VLLM_TRAIN_PY=$RLVR_ENVS/vllm_train/bin/python
VLLM_EVAL_PY=$RLVR_ENVS/vllm_eval/bin/python
die() { echo "$*" >&2; exit 1; }
need() { [ -x "$1" ] || die "$1 is missing: run scripts/00_setup_env.sh"; }
base_model() {  # path of the base model in the local cache
  local p=$HF_HOME/hub/models--${BASE_MODEL//\//--}/snapshots/$BASE_REVISION
  [ -d "$p" ] || die "base model not found in $HF_HOME: run scripts/02_download_data.sh"
  echo "$p"
}
