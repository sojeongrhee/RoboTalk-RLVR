"""Locations, all overridable through environment variables (scripts/common.sh sets the same defaults)."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"


def _env(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default)


ROBOTALK_ROOT = _env("ROBOTALK_ROOT", REPO / "third_party" / "robotalk")
ENVS = _env("RLVR_ENVS", REPO / "envs")
DATASET_ROOT = _env("RLVR_DATASET", REPO / "datasets" / "robotalk_rendered")
SIM_PYTHON = ENVS / "sim" / "bin" / "python"
TRAIN_PYTHON = ENVS / "train" / "bin" / "python"
VLLM_TRAIN_PYTHON = ENVS / "vllm_train" / "bin" / "python"
VLLM_EVAL_PYTHON = ENVS / "vllm_eval" / "bin" / "python"

# RoboTalk files, relative to ROBOTALK_ROOT
SCENE_CACHE = "configs/eval/scene_compatibility_cache_v2.json"
SPLIT_FILE = "configs/splits/43_train_10_heldout.json"
COHORT_FILE = "configs/eval/fixed_live_sim_cohort.json"
EXPERIMENTS_FILE = "configs/experiments.yaml"
CACHE = _env("RLVR_CACHE", REPO / ".cache")  # compiled kernels of vLLM
