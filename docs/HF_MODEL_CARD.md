---
license: apache-2.0
base_model: Qwen/Qwen3-VL-8B-Instruct
library_name: peft
pipeline_tag: image-text-to-text
language:
- en
datasets:
- DorianAtSchool/RoboTalk
tags:
- lora
- robotics
- multi-agent
- tool-use
- reinforcement-learning
---

# RoboTalk-RLVR

RL with verifiable rewards for two-robot VLM collaboration in RoboTalk (Qwen3-VL-8B LoRA), evaluated on unseen tasks and heterogeneous robot teams.

LoRA adapters for [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) that act as decentralized
policies for two-robot kitchen tasks in [RoboTalk](https://arxiv.org/abs/2609.23997). Each robot runs its own copy of the
policy, sees its own camera images, and communicates with its partner in natural language while calling high-level skills
(look, navigate, pick, place, wait, ...). We start from a small supervised model trained on 615 demonstrations and continue
with reinforcement learning from verifiable rewards (RLVR): the reward is computed by the symbolic task checker and needs no
further demonstrations and no learned reward model.

## Contents

| Folder | What it is |
|---|---|
| `sft15/` | The starting point: supervised fine-tuning on 15 demonstrations per task, 615 demonstrations in total (41 tasks). |
| `rl/` | The RL model: starts from `sft15` and is trained for 90 RL updates. |

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base_id = "Qwen/Qwen3-VL-8B-Instruct"
processor = AutoProcessor.from_pretrained(base_id)
base = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "sojeongrhee/robotalk-rlvr", subfolder="rl")  # or subfolder="sft15"
model.eval()
```

The tokenizer and the processor are those of the base model, unchanged. The adapters were trained and evaluated with base
revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. They expect the RoboTalk prompt, tool definitions and observations;
outside that format their behaviour was not tested. Use the code repository below to run episodes.

Code: https://github.com/sojeongrhee/RoboTalk-RLVR

## Training of `rl/`

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen3-VL-8B-Instruct |
| LoRA | r = 16, alpha = 32, on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; dropout 0 during RL |
| Starting point | `sft15` |
| RL updates | 90 |
| Batch per update | 8 start conditions x 8 episodes = 64 episodes |
| Start conditions | 720 different ones, each used once |
| KL coefficient | 0.01, against the frozen `sft15` model |
| Learning rate | 7e-5, 3 warm-up updates |
| Other | one optimizer step per update, gradient norm clipped at 1.0, no entropy bonus, sampling temperature 1.0 |
| Policy | one set of weights shared by both robots |
| Seed | 0 (one run) |

### Reward

The return of an episode is

```
R = S + 0.5 (Psi_end - Psi_start) - 0.1 [a call was rejected] - 0.1 N_repeat
```

- `S` is 1 if the goal is reached without any rejected call (strict success), otherwise 0.
- `Psi = 0.25 open + 0.75 Phi` measures progress. `open` covers the opening phase, in which the robots agree on a plan.
  `Phi` is the mean score of the goal conditions that do not hold at the start; an object condition gives part of the score
  when the object is accessible and when it has left its start place.
- The third term is charged once per episode, at the first rejected call.
- `N_repeat` counts messages, observations and waits that repeat one of the robot's last 4 calls although the state has not
  changed.

The advantage of an episode is its return minus the mean return of the other 7 episodes from the same start condition. It is
given to all decisions of both robots in the episode, and it is scaled down when its mean magnitude in a batch exceeds a fixed
reference value.

## Training data

- **`sft15`**: 615 official demonstrations of the [RoboTalk dataset](https://huggingface.co/datasets/DorianAtSchool/RoboTalk)
  (v1.0), 15 for each of 41 tasks.
- **`rl`**: 720 start conditions from the 43 RoboTalk training tasks. They are the start states of official demonstrations that
  are not among the 615. Only the start states are used; the demonstrated actions are not shown to the model.

The 10 evaluation tasks are used in neither stage.

## Evaluation

Strict success / goal reached, in %. Strict success: the goal is reached and no call was refused. All episodes come from 10 tasks that are in no training set.
Teams: A = Panda, B = GR1, C = UR5e. AA has 100 episodes; AB and AC have 200, every AA start twice, once with each robot as coordinator. Decoding is greedy.

| Policy | Demonstrations | L0 AA | L0 AB | L0 AC | L1-v5 AA | L1-v5 AB | L1-v5 AC |
|---|---|---|---|---|---|---|---|
| `sft15` | 615 | 40.0 / 51.0 | 45.5 / 59.0 | 42.0 / 55.0 | 29.0 / 41.0 | 17.5 / 27.5 | 32.5 / 45.5 |
| SFT-30 (RoboTalk) | 30 per task | 53.0 / 62.0 | 51.5 / 62.0 | 55.0 / 62.0 | – | – | – |
| SFT-150 (RoboTalk) | 150 per task | 61.5 / 68.0 | 61.8 / 70.0 | 62.0 / 69.5 | 45.0 / 51.0 | 30.5 / 38.3 | 52.0 / 58.5 |
| **`rl`** | 615 | **67.0 / 74.7** | **66.8 / 74.2** | **67.0 / 73.5** | **47.0 / 51.0** | **40.8 / 47.5** | **54.0 / 58.5** |

Repeated evaluations of the same weights are averaged (number of runs and range of strict success: SFT-150 L0 AA 2 runs, 61.0–62.0; SFT-150 L0 AB 2 runs, 61.5–62.0; SFT-150 L1-v5 AB 2 runs, 30.0–31.0; rl L0 AA 3 runs, 66.0–68.0; rl L0 AB 3 runs, 65.5–68.0; rl L1-v5 AB 2 runs, 39.5–42.0); all other entries are one run.
"–": not measured with these evaluation settings. L1-v5 was run without robot cards. SFT-30 and SFT-150 are the adapters published by RoboTalk, evaluated in the same way.

- rl has a much higher strict success than sft15 in all six settings: +18.0 to +27.0 percentage points, with all 95 % intervals above zero (for example L1-v5 AB: +23.3 [+15.0, +31.8]).
- The difference to SFT-150 is largest on L1-v5 AB: +10.3 [+2.5, +18.3] points. In the other five settings (all of L0, L1-v5 AA and AC), its 95 % interval contains zero.
- The policy was trained once, with one seed.

Differences in strict success in percentage points, with 95 % intervals (bootstrap over the 100 scenes, 10,000 draws; repeated runs and the two episodes of an AB or
AC scene are averaged first):

| Setting | rl − sft15 | rl − SFT-150 |
|---|---|---|
| L0 AA | +27.0 [+15.0, +38.7] | +5.5 [−5.5, +16.0] |
| L0 AB | +21.3 [+9.5, +32.7] | +5.1 [−5.1, +15.0] |
| L0 AC | +25.0 [+13.5, +36.5] | +5.0 [−5.5, +15.0] |
| L1-v5 AA | +18.0 [+7.0, +29.0] | +2.0 [−9.0, +13.0] |
| L1-v5 AB | +23.3 [+15.0, +31.8] | +10.3 [+2.5, +18.3] |
| L1-v5 AC | +21.5 [+11.0, +32.0] | +2.0 [−8.0, +12.0] |

- **L0** keeps the RoboTalk rules and skills unchanged; they do not check whether the arm can reach. **L1-v5** is our stricter mode: a pick or place is refused when the
  arm of that robot cannot reach the object or the target place. No model was trained with this check.
- **Robots.** Panda and UR5e stand on an Omron mobile base, GR1 on a floating base.
- **SFT-150** and **SFT-30** are the official RoboTalk adapters trained on 150 and 30 demonstrations per task, for example
  [RoboTalk-Qwen3-VL-8B-Instruct-150traj](https://huggingface.co/DorianAtSchool/RoboTalk-Qwen3-VL-8B-Instruct-150traj). They are not part of this repository.
- **Choice of the checkpoint.** Update 90 was chosen by its scores on the same held-out scenes, so the scores of `rl` may be somewhat too high.

### Same-episode comparison (rl vs SFT-150, strict)

Episodes are paired by scene and, for AB and AC, by coordinator. McNemar p: exact two-sided test on the episodes that only one model solves strictly.

| Setting | Both succeed | Only rl | Only SFT-150 | Both fail | McNemar p |
|---|---|---|---|---|---|
| L0 AA | 50 | 18 | 12 | 20 | 0.36 |
| L0 AB | 100 | 31 | 24 | 45 | 0.42 |
| L0 AC | 97 | 37 | 27 | 39 | 0.26 |
| L1-v5 AA | 29 | 18 | 16 | 37 | 0.86 |
| L1-v5 AB | 45 | 34 | 17 | 104 | 0.024 |
| L1-v5 AC | 73 | 35 | 31 | 61 | 0.71 |

This table uses the first evaluation of each model, so it can differ slightly from the main table, which averages repeated evaluations.

On L1-v5 AB, 34 episodes are solved strictly only by rl and 17 only by SFT-150.

## Evaluation environment

The inference server compiles GPU kernels with Triton, which calls NVIDIA's assembler `ptxas`. The results were produced with the `ptxas` of CUDA 13.1 (13.1.115),
selected with `TRITON_PTXAS_PATH`, and a new, empty kernel cache. Scores can differ with another version of `ptxas`, so please evaluate with this setup. Evaluating
the same checkpoint again in this setup gave strict success within 0 to 3 percentage points.

**(A) Docker.** We used NVIDIA's PyTorch image 26.02, `nvcr.io/nvidia/pytorch:26.02-py3` (amd64 digest
`sha256:4e00bc7a955f8f6f88d53397b0c604a74ae5b4e9a7cd2b1be810052b86694717`). It already contains the right `ptxas` and `uv`:

```bash
docker run --gpus all --ipc=host -it -v "$PWD":/work -w /work nvcr.io/nvidia/pytorch:26.02-py3
# inside the container:
apt-get update && apt-get install -y linux-libc-dev libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglx-mesa0
git clone https://github.com/sojeongrhee/RoboTalk-RLVR
cd RoboTalk-RLVR
scripts/00_setup_env.sh sim vllm_eval
scripts/01_install_robotalk.sh
scripts/02_download_data.sh model
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
```

**(B) Your own machine.** Install as described in the [code repository](https://github.com/sojeongrhee/RoboTalk-RLVR#install) and get the `ptxas` of CUDA 13.1. The CUDA Toolkit 13.1.1 contains it
([download](https://developer.nvidia.com/cuda-toolkit-archive)); the compiler archive of that toolkit (30 MB, no root needed) is enough:

```bash
mkdir -p .cache/cuda-13.1
curl -L https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-13.1.115-archive.tar.xz | tar xJ -C .cache/cuda-13.1 --strip-components=1
export TRITON_PTXAS_PATH=$PWD/.cache/cuda-13.1/bin/ptxas
```

**In both cases**, start with a new, empty kernel cache, because kernels in an old cache are used again even if they were compiled by
another `ptxas`:

```bash
export RLVR_CACHE=$PWD/.cache/ptxas-13.1     # a folder that does not exist yet
export TRITON_CACHE_DIR=$RLVR_CACHE/triton   # the evaluation scripts use this folder
```

Show which `ptxas` Triton uses; the output must name release 13.1, V13.1.115:

```bash
envs/vllm_eval/bin/python -c "
import subprocess
from triton import knobs
ptxas = knobs.nvidia.ptxas.path
print(ptxas)
print(subprocess.check_output([ptxas, '--version'], text=True))"
```

Then run the evaluation in the same shell. Afterwards, the compiled kernels must all say `.version 9.1` (CUDA 13.1):

```bash
scripts/30_eval_l0.sh AB sojeongrhee/robotalk-rlvr/rl
grep -rhm1 '^\.version' --include='*.ptx' $TRITON_CACHE_DIR | sort | uniq -c
```

The RL rollouts and the evaluations use different versions of vLLM: 0.30.0 for the rollouts, 0.27.1 for every evaluation.

## Intended use and limitations

For research on communication and coordination between robots. The skills are scripted simulator tools and success is judged by a
symbolic checker, so the results say nothing about low-level motor control. The models were tested only in simulation and
must not be used to control physical robots without separate safety measures.

## License and attribution

The adapters are released under Apache-2.0.

- Base model: Qwen3-VL-8B-Instruct, Apache-2.0.
- Dataset: RoboTalk, Apache-2.0. Its images are renders of [RoboCasa365](https://github.com/robocasa/robocasa) scenes and
  assets, which the RoboCasa team licenses under CC BY 4.0.
- The trajectory text of the dataset was generated with Google Gemini. The dataset authors state that users are responsible
  for complying with the applicable model terms of service.

This is independent work and not an official release of the RoboTalk authors or the Qwen team.

## Citation

Please cite the RoboTalk paper and dataset:

```bibtex
@article{robotalk2026,
  title   = {RoboTalk: Learning Multi-Robot Communication and Coordination from Multimodal Demonstrations},
  author  = {Benhamou Goldfajn, Dorian and Nakamura, Mason and Mahmud, Saaduddin and Svegliato, Justin and Wray, Kyle H. and Zilberstein, Shlomo},
  journal = {arXiv preprint arXiv:2609.23997},
  year    = {2026}
}
```
