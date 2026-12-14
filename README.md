
https://github.com/user-attachments/assets/a0ab5feb-9770-44aa-887d-4a51892a07f8
# RoboTalk-RLVR: reinforcement learning with verifiable rewards for two communicating robots

[한국어](README.ko.md)

Two robots share a kitchen. Each robot is controlled by its own copy of a vision-language model, sees only its own pictures and messages,
and must agree with the other one on who does what ([RoboTalk](https://github.com/DorianAtSchool/robotalk)). RoboTalk trains such policies
on demonstrations. Here a small demonstration set (sft15: 15 trajectories per task, 615 in total) only gives a start policy, and
reinforcement learning does the rest: RoboTalk's symbolic verifier scores whole rollouts, and a rollout is compared with seven others from the
same start. After 90 updates the policy solves 66.8 % of 200 held-out episodes with a Panda + GR1 team without a single refused call, up from
45.5 % after sft15. Training used two Pandas only. The repository contains the
data selection, SFT, RL, two evaluations (L0, and L1-v5 with a reach check for every robot body) and a demo renderer.

## Demos

**Clip 1: one scene, three teams**

<!-- DEMO CLIP 1: rl, L0, AA / AB / AC (readme_rl_team_composition_L0.mp4) -->



https://github.com/user-attachments/assets/948c01c4-43c5-4c43-8156-1bdd823c0258


rl, L0, teams AA, AB and AC on the same scene (cluster_items_for_clearing): all three reach the goal without a refused call.

**Clip 2: homogeneous (AA), heterogeneous team (AB, AC) with rl**


https://github.com/user-attachments/assets/c69b1143-75d8-4c1e-b6cb-a5aca13e9479



https://github.com/user-attachments/assets/43b1abba-9d16-4403-b954-15001ae00875


https://github.com/user-attachments/assets/57171c52-2e86-40d1-bbcf-af2bffd743ec


**Clip 3: the same scene with SFT-150 and rl**

<!-- DEMO CLIP 2: SFT-150 vs rl, L1-v5 AB (readme_L1-v5_SFT-150_vs_rl.mp4) -->
https://github.com/user-attachments/assets/5b11b982-88df-43b6-ab82-43bb7d56c2fb

SFT-150, then rl, L1-v5, team AB (meat_skewer_assembly): SFT-150 fails after GR1's out-of-reach picks are refused, rl succeeds strictly; an episode where only rl succeeds; selected example, not representative of average performance.

**Clip 4: rl after a refused pick**

<!-- DEMO CLIP 3: rl, L1-v5 AB (readme_rl_L1-v5_recovery.mp4) -->
https://github.com/user-attachments/assets/a88cb2f5-afdb-4df9-a495-f7ef40f9ed5a

rl, L1-v5, team AB (cluster_items_for_clearing): the Panda's pick is refused by the reach check, GR1 moves the object instead; goal reached, not strict (one refused call).

More demos: [GitHub Release v1.0](https://github.com/sojeongrhee/RoboTalk-RLVR/releases/tag/v1.0)
- `demos_rl.zip`: rl videos and rl vs SFT-150 comparison videos
- `demos_baselines.zip`: SFT-150 and sft15 videos

The videos replay the recorded actions of evaluation episodes in the simulator, without the model.

## Results

Strict success / goal reached, in %. Strict success: the goal is reached and no call was refused. All episodes come from 10 tasks that are in no training set.
Teams: A = Panda, B = GR1, C = UR5e. AA has 100 episodes; AB and AC have 200, every AA start twice, once with each robot as coordinator.

| Policy | Demonstrations | L0 AA | L0 AB | L0 AC | L1-v5 AA | L1-v5 AB | L1-v5 AC |
|---|---|---|---|---|---|---|---|
| sft15 (start of RL) | 615 | 40.0 / 51.0 | 45.5 / 59.0 | 42.0 / 55.0 | 29.0 / 41.0 | 17.5 / 27.5 | 32.5 / 45.5 |
| SFT-30 (RoboTalk) | 30 per task | 53.0 / 62.0 | 51.5 / 62.0 | 55.0 / 62.0 | – | – | – |
| SFT-150 (RoboTalk) | 150 per task | 61.5 / 68.0 | 61.8 / 70.0 | 62.0 / 69.5 | 45.0 / 51.0 | 30.5 / 38.3 | 52.0 / 58.5 |
| **rl** (sft15 + 90 updates) | 615 | **67.0 / 74.7** | **66.8 / 74.2** | **67.0 / 73.5** | **47.0 / 51.0** | **40.8 / 47.5** | **54.0 / 58.5** |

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

<details>
<summary>Per-task breakdown (L1-v5 AB)</summary>

20 episodes per task (10 scenes, two coordinators), strict successes in the same first evaluations.

| Task | rl | SFT-150 | Only rl | Only SFT-150 |
|---|---|---|---|---|
| arrange_bread_bowl | 1 | 0 | 1 | 0 |
| beverage_organization | 14 | 11 | 3 | 0 |
| cluster_items_for_clearing | 4 | 0 | 4 | 0 |
| distribute_chicken | 19 | 14 | 5 | 0 |
| garnish_cake | 0 | 2 | 0 | 2 |
| hot_dog_setup | 7 | 9 | 3 | 5 |
| meat_skewer_assembly | 10 | 6 | 5 | 1 |
| prepare_cheese_station | 9 | 12 | 4 | 7 |
| prepare_sandwich_station | 15 | 8 | 9 | 2 |
| serve_meal_juice | 0 | 0 | 0 | 0 |

</details>

All of these numbers were measured with `ptxas` 13.1, see [Reproducing the numbers](#reproducing-the-numbers).

## Training process

Held-out scores of the checkpoints on L0, strict success / goal reached in % (first evaluation of each):

| Update | L0 AA | L0 AB |
|---|---|---|
| 50 | 64.0 / 72.0 | 62.0 / 69.5 |
| 60 | 62.0 / 67.0 | 66.0 / 71.0 |
| 70 | 59.0 / 71.0 | 61.5 / 72.5 |
| 80 | 56.0 / 67.0 | 56.5 / 67.0 |
| **90 (released)** | **68.0 / 75.0** | **65.5 / 72.5** |

Update 90 was chosen by these held-out scores, so the scores of the released model may be somewhat too high.

Strict success during training, as the mean of the last 10 updates (64 rollout episodes per update). These are **training conditions** with sampled answers (temperature 1), not
held-out tasks:

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2563eb"}}}}%%
xychart-beta
    title "Training conditions, mean of the last 10 updates"
    x-axis "RL update" 10 --> 90
    y-axis "strict success (%)" 50 --> 100
    line [58.9, 64.2, 65.8, 67.0, 69.8, 72.2, 74.8, 76.7, 75.8, 73.9, 75.5, 75.0, 75.6, 75.6, 75.9, 75.2, 76.4, 77.7, 77.5, 79.8, 81.4, 82.0, 80.5, 78.4, 77.3, 78.3, 76.9, 77.0, 76.1, 76.4, 73.1, 72.2, 72.7, 76.4, 76.7, 77.2, 78.8, 77.8, 80.5, 79.1, 80.2, 81.9, 82.7, 80.3, 81.4, 82.2, 81.4, 81.6, 80.6, 82.7, 84.4, 84.2, 84.4, 84.8, 84.2, 83.6, 82.3, 81.7, 83.4, 83.0, 83.1, 83.0, 84.8, 85.5, 85.6, 84.4, 86.7, 87.7, 84.7, 85.3, 82.3, 82.7, 82.8, 83.0, 83.9, 85.9, 84.8, 84.2, 85.0, 83.6, 86.1]
```

## Reproducing the numbers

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

**(B) Your own machine.** Install as described in [Install](#install) and get the `ptxas` of CUDA 13.1. The CUDA Toolkit 13.1.1 contains it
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

## Requirements

- Linux x86_64, [uv](https://docs.astral.sh/uv/), git, a C compiler with kernel headers (`linux-libc-dev`), Mesa's EGL library (`libegl-mesa0`,
  for software rendering in the evaluations).
- RL: 2 GPUs. Our run used 2 x H200 (NVIDIA driver 580) and at most 122 and 115 GiB of their memory. SFT: 2 GPUs. Evaluation: 1 GPU with about 32 GB.
- 32 or more CPU cores for RL (32 simulator processes), 12 to 16 for evaluation.
- Disk: about 65 GB for environments, kitchen assets, base model and data; RL adds about 0.4 GB per update.

| Step | Time (2 x H200) |
|---|---|
| RL, 90 updates | about 14.5 hours = 29 GPU hours |
| L0 evaluation AB, 200 episodes, one GPU | about 13 minutes |
| L1-v5 evaluation AB, 200 episodes, one GPU | about 17 minutes |

## Install

```bash
git clone https://github.com/sojeongrhee/RoboTalk-RLVR
cd RoboTalk-RLVR
scripts/00_setup_env.sh             # four virtual environments in envs/
scripts/01_install_robotalk.sh      # RoboTalk f853248 in third_party/robotalk and the kitchen assets (10 GB download)
scripts/02_download_data.sh         # base model and the needed files of the dataset, version v1.0
```

For evaluation only, `scripts/00_setup_env.sh sim vllm_eval` and `scripts/02_download_data.sh model` are enough. Locations can be changed with
environment variables; `scripts/common.sh` lists them.

The dataset download fetches about 2,000 files. Hugging Face limits anonymous requests; the script then waits and continues by itself. Logging in to a
Hugging Face account beforehand raises the limit. The script can be started again at any time and continues where it stopped.

Versions: simulator MuJoCo 3.3.1; training torch 2.7.1+cu128, transformers 4.57.6, peft 0.19.1; inference vLLM 0.30.0 for the RL rollouts and
vLLM 0.27.1 for all evaluations, as in our runs.

Quick check of the installation (CPU, about 1 minute, no model needed):

```bash
scripts/90_quick_tests.sh
```

## Data and SFT

```bash
scripts/10_select_sft15.sh                    # optional: selects the 615 trajectories again, equal to data/sft15_ids.json
scripts/11_render_sft_data.sh                 # training layout from the published images
scripts/12_train_sft15.sh runs/sft15          # LoRA r 16, alpha 32, lr 1e-4, 1 epoch
```

The released sft15 adapter was trained on the images that RoboTalk publishes. `scripts/11_render_sft_data.sh render` replays the published symbolic
trajectories in the simulator and renders all observation images again. In our comparison (49 trajectories, 2184 images), 70 % of the files were identical
to the published ones and 25 % differed by rendering noise. The other 5 %, all in 5 trajectories, show a robot in a slightly or clearly different place, probably because RoboCasa
draws parts of a kitchen without a seed.

The selection starts from a given list of 6 trajectories per task (`data/selection/sft6_ids.json`) and adds 9 per task by the rule
described in `robotalk_rlvr/sft/select.py`. Two of the 43 training tasks have no usable trajectory.

## RL

```bash
scripts/20_train_rl.sh runs/sft15 runs/rl     # result: runs/rl/final_adapter
```

90 updates; every update collects 8 rollouts from each of 8 start conditions (64 episodes, two Pandas) and takes one optimizer step. The 720
conditions and their order are in `data/rl_conditions.json`; none of them belongs to sft15 or to a held-out task. Learning rate 7e-5 after three warm-up
updates, KL coefficient 0.01, a checkpoint every 10 updates; the state after update 90 is the final adapter.

**Reward.** Let x_t be the state of RoboTalk's symbolic state machine before cycle t, and T the number of cycles.

```
Psi(x)  = 0.25 open(x) + 0.75 Phi(x)          open: share of the two opening message rounds that is done
                                              Phi:  mean progress of the goal conditions that were open at the start
q_t     = 1 while no call of the team was refused before cycle t, else 0
Xi_t    = 0.5 Psi(x_t) + 0.1 q_t
r_t     = Xi_{t+1} - Xi_t - 0.1 rep_t + S 1[t = T-1]
R'      = sum_t r_t = S + 0.5 (Psi_T - Psi_0) + 0.1 (q_T - q_0) - 0.1 sum_t rep_t
```

`S` is strict success (0 or 1). `rep_t` counts repeats in cycle t: a message, look or wait that equals one of the same agent's last four calls while
the state has not changed. A goal condition has progress 1 when it holds; before that, 1/4 when its object can be reached (not in a closed
container) and another 1/4 when the object has also left its start place.

**Advantage.** For episode i, A_i = R'_i minus the mean R' of the other 7 episodes with the same start condition. Every decision d of the episode gets
A_d = s A_i with the weight w_d = 1 / (|E| 2 n_d), where |E| is the number of episodes in the batch and n_d the number of decisions of this agent in this
episode. The factor s = min(1, M0 / M) with M = sum_d w_d |A_i| limits the size of a batch to M0 = 0.308, measured once with the start policy.

**Loss.** With pi_ref the frozen sft15 policy and r_s = log pi_ref(y_s) - log pi(y_s) for every token s of an answer,

```
L = sum_d w_d / 32  sum_s [ -A_d log pi(y_s) + 0.01 (exp(r_s) - r_s - 1) ]
```

## Evaluation

```bash
scripts/30_eval_l0.sh AB runs/rl/final_adapter            # team AA, AB or AC
scripts/30_eval_l0.sh AB sojeongrhee/robotalk-rlvr/rl       # adapter from Hugging Face: repository/subfolder
scripts/31_eval_l1v5.sh AB none runs/rl/final_adapter     # none or card
scripts/40_summarize.sh                                   # table of all runs: strict, goal, deadlocks, budget, refused by the reach check
```

**L0** uses RoboTalk's simulator and rules. The robot bodies differ in looks, size and camera position only.

**L1-v5** adds one thing: after a pick or place that RoboTalk accepts, the robot's arm must have a collision-free configuration that reaches the
target. The check tries 20 base positions around the place the robot stands in and 20 around the place RoboTalk's own navigation would choose for
the object, with 3 approach directions and 10 start configurations each. If none works, the call is undone and refused with a short text. RoboTalk's own
verdicts (preconditions, goals, messages, time) stay as they are. With `card`, both agents also read a short description of both robots. The rules have the
hash `e2d3e6b7abf19420`; `scripts/31_eval_l1v5.sh` starts only when rules, evaluation sets, card texts, code and RoboTalk's simulator files equal
`robotalk_rlvr/l1/freeze.json`.

## Demo video

```bash
scripts/50_make_demo.sh runs/eval/<RUN>/episodes/g000_a0/e0
```

The recorded calls of the episode run again in the simulator, without the model. If any verdict differs from the record, no video is made.
The video shows one fixed outside camera with captions; `demo_manifest.json` holds the recorded and the replayed result.

## Released adapters

`https://huggingface.co/sojeongrhee/robotalk-rlvr` has two LoRA adapters for `Qwen/Qwen3-VL-8B-Instruct`: `sft15/` and `rl/`.

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText
base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3-VL-8B-Instruct", revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", dtype="bfloat16")
model = PeftModel.from_pretrained(base, "sojeongrhee/robotalk-rlvr", subfolder="rl")
```

The prompts are RoboTalk's: use the evaluation scripts to run the policy. To start RL from the released adapter, download `sft15/` and give its folder to
`scripts/20_train_rl.sh`.

## Relation to RoboTalk

This repository uses RoboTalk f853248 without modification and implements four features, such as more robot teams, in its own code. RoboTalk is cloned by
`scripts/01_install_robotalk.sh`; no file of it is copied or patched on disk.

| Feature | File | How |
|---|---|---|
| Teams with GR1 (B) and UR5e (C) | `robotalk_rlvr/compat/robots.py`, `robot_models.py` | subclasses of the task environment, the trajectory runner and the tool executor |
| Decision ids in the episode record | `robotalk_rlvr/compat/harness.py` | written into the result after the episode, from the request log of the policy |
| Failed requests end an episode instead of counting as a refused call | `robotalk_rlvr/compat/harness.py` | an exception class that RoboTalk's harness lets through |
| Same start state for all rollouts of a condition | `robotalk_rlvr/compat/scene.py` | seeded scene construction; wraps two functions at run time (training only), explained in the file |

## Tests

| Command | Checks |
|---|---|
| `scripts/90_quick_tests.sh` | data files, freeze, simulator with three teams, reach check, seeded start, reward of a short scripted episode |
| `tests/check_l1v5.py --l1 RUN --l0 RUN` | the four freeze tests of L1-v5 on recorded episodes |
| `tests/check_advantages.py RUN` | advantages of stored RL batches against the ones used in training |
| `tests/check_updates.py RUN --init-adapter FOLDER` | optimizer steps on stored RL batches against the training record (2 GPUs) |

## Licenses

| Component | License |
|---|---|
| This repository | Apache-2.0, see [LICENSE](LICENSE) |
| RoboTalk code; dataset and published adapters | Apache-2.0 |
| RoboCasa365 code inside RoboTalk | MIT |
| RoboCasa365 kitchen assets (downloaded separately) | CC BY 4.0 |
| robosuite (RoboTalk's fork) | MIT |
| MuJoCo, Transformers, PEFT, Accelerate, vLLM | Apache-2.0 |
| PyTorch | BSD-3-Clause |
| Qwen3-VL-8B-Instruct | Apache-2.0 |

RoboTalk's trajectories were generated with Google Gemini; its README asks users to follow the terms of that service.

## Citation

Please cite RoboTalk and the simulators it is built on:

```bibtex
@article{robotalk2026,
  title   = {RoboTalk: Learning Multi-Robot Communication and Coordination from Multimodal Demonstrations},
  author  = {Benhamou Goldfajn, Dorian and Nakamura, Mason and Mahmud, Saaduddin and Svegliato, Justin and Wray, Kyle H. and Zilberstein, Shlomo},
  journal = {arXiv preprint arXiv:2609.23997},
  year    = {2026}
}
@inproceedings{robocasa365,
  title     = {RoboCasa365: A Large-Scale Simulation Framework for Training and Benchmarking Generalist Robots},
  author    = {Soroush Nasiriany and Sepehr Nasiriany and Abhiram Maddukuri and Yuke Zhu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
@inproceedings{robocasa2024,
  title     = {RoboCasa: Large-Scale Simulation of Everyday Tasks for Generalist Robots},
  author    = {Soroush Nasiriany and Abhiram Maddukuri and Lance Zhang and Adeet Parikh and Aaron Lo and Abhishek Joshi and Ajay Mandlekar and Yuke Zhu},
  booktitle = {Robotics: Science and Systems (RSS)},
  year      = {2024}
}
@article{robosuite2020,
  title   = {robosuite: A Modular Simulation Framework and Benchmark for Robot Learning},
  author  = {Yuke Zhu and Josiah Wong and Ajay Mandlekar and Roberto Mart{\'\i}n-Mart{\'\i}n and Abhishek Joshi and Soroush Nasiriany and Yifeng Zhu and Kevin Lin},
  journal = {arXiv preprint arXiv:2009.12293},
  year    = {2020}
}
```
