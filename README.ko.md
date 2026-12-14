# RoboTalk-RLVR: 대화하는 두 로봇을 판정기 보상으로 강화학습하기

[English](README.md)

두 로봇이 한 주방에서 함께 일해요. 로봇마다 시각-언어 모델이 하나씩 붙어 있고, 자기 카메라 그림과 받은 메시지만 봐요. 그래서 누가 무엇을 할지 말로
정해야 해요([RoboTalk](https://github.com/DorianAtSchool/robotalk)). RoboTalk은 시연으로 이런 정책을 학습해요. 여기서는 적은 시연(sft15: 작업마다
15개, 모두 615개)으로 시작 정책만 만들고, 나머지는 강화학습으로 배워요. RoboTalk의 기호 판정기가 에피소드 전체에 점수를 주고, 같은 시작 상태에서 돌린 다른
7편과 비교해요. 90 update 뒤 정책은 Panda + GR1 팀의 heldout 200편 중 66.8 %를 거절 없이 끝내요. sft15는 45.5 %예요. 학습에는 Panda 두 대만 썼어요. 이 저장소에는 시연 선택, SFT, RL, 평가 두 가지(L0, 로봇 몸마다 팔이 닿는지 검사하는 L1-v5), 데모 영상 코드가 있어요.

## 데모

<!-- DEMO CLIP 1: team composition L0 -->

L0의 같은 장면(케이크 장식)을 SFT-150이 세 팀으로 풀어요: Panda 두 대, Panda + GR1, Panda + UR5e. 세 팀 모두 거절 없이 성공해요.

<!-- DEMO CLIP 2: L1-v5 SFT-150 vs rl -->

L1-v5의 같은 장면(꼬치 두 개를 오븐 트레이로 옮기기)을 Panda + GR1 팀이 풀어요. SFT-150은 팔이 닿지 않는 꼬치를 GR1에게 맡겨 집기가 거절되고, 두 로봇이 서로
기다리다가 실패해요. rl은 Panda가 꼬치 두 개를 모두 옮겨 거절 없이 끝내요.

전체 영상은 [Release v1.0](https://github.com/sojeongrhee/RoboTalk-RLVR/releases/tag/v1.0)에 첨부했어요: `public_demos.zip`(30편)과 `public_demos_rl.zip`(41편). 평가에 기록된 행동을 모델 없이 시뮬레이터에서
다시 실행한 영상이에요. 고른 예시라서 성공률을 나타내지 않아요. 영상 자막은 한국어이고, 로봇의 메시지는 영어예요.

<details>
<summary>영상 목록</summary>

`public_demos.zip`

| 파일 | 모델 | 팀 | 결과 |
|---|---|---|---|
| `reach_check_L1-v5_Panda_vs_GR1.mp4` | none (check only) | L1-v5, Panda and GR1 | no episode verdict |
| `team_composition_L0.mp4` | official SFT-150 | L0 AA, AB, AC | all three: goal yes, strict yes, 0 rejected |
| `official_SFT-150/L0_AA_budget_distribute_chicken_s033.mp4` | official SFT-150 | L0 AA | goal no, strict no, 1 rejected |
| `official_SFT-150/L0_AA_deadlock_serve_meal_juice_s039.mp4` | official SFT-150 | L0 AA | goal no, strict no, 0 rejected |
| `official_SFT-150/L0_AA_recover_hot_dog_setup_s005.mp4` | official SFT-150 | L0 AA | goal yes, strict no, 1 rejected |
| `official_SFT-150/L0_AA_success_beverage_organization_s011.mp4` | official SFT-150 | L0 AA | goal yes, strict yes, 0 rejected |
| `official_SFT-150/L0_AA_success_garnish_cake_s004.mp4` | official SFT-150 | L0 AA | goal yes, strict yes, 0 rejected |
| `official_SFT-150/L0_AB_budget_arrange_bread_bowl_s100.mp4` | official SFT-150 | L0 AB | goal no, strict no, 5 rejected |
| `official_SFT-150/L0_AB_deadlock_cluster_items_for_clearing_s004.mp4` | official SFT-150 | L0 AB | goal no, strict no, 0 rejected |
| `official_SFT-150/L0_AB_recover_hot_dog_setup_s010.mp4` | official SFT-150 | L0 AB | goal yes, strict no, 1 rejected |
| `official_SFT-150/L0_AB_recover_prepare_sandwich_station_s016.mp4` | official SFT-150 | L0 AB | goal yes, strict no, 1 rejected |
| `official_SFT-150/L0_AB_success_arrange_bread_bowl_s120.mp4` | official SFT-150 | L0 AB | goal yes, strict yes, 0 rejected |
| `official_SFT-150/L0_AB_success_meat_skewer_assembly_s012.mp4` | official SFT-150 | L0 AB | goal yes, strict yes, 0 rejected |
| `official_SFT-150/L0_AB_success_prepare_cheese_station_s035.mp4` | official SFT-150 | L0 AB | goal yes, strict yes, 0 rejected |
| `official_SFT-150/L0_AC_deadlock_serve_meal_juice_s078.mp4` | official SFT-150 | L0 AC | goal no, strict no, 0 rejected |
| `official_SFT-150/L0_AC_success_prepare_sandwich_station_s096.mp4` | official SFT-150 | L0 AC | goal yes, strict yes, 0 rejected |
| `sft15/L0_AA_budget_cluster_items_for_clearing_s022.mp4` | sft15 | L0 AA | goal no, strict no, 1 rejected |
| `sft15/L0_AA_deadlock_serve_meal_juice_s039.mp4` | sft15 | L0 AA | goal no, strict no, 0 rejected |
| `sft15/L0_AA_recover_hot_dog_setup_s085.mp4` | sft15 | L0 AA | goal yes, strict no, 1 rejected |
| `sft15/L0_AA_success_beverage_organization_s011.mp4` | sft15 | L0 AA | goal yes, strict yes, 0 rejected |
| `sft15/L0_AA_success_garnish_cake_s004.mp4` | sft15 | L0 AA | goal yes, strict yes, 0 rejected |
| `sft15/L0_AB_budget_arrange_bread_bowl_s021.mp4` | sft15 | L0 AB | goal no, strict no, 1 rejected |
| `sft15/L0_AB_deadlock_arrange_bread_bowl_s120.mp4` | sft15 | L0 AB | goal no, strict no, 1 rejected |
| `sft15/L0_AB_deadlock_cluster_items_for_clearing_s064.mp4` | sft15 | L0 AB | goal no, strict no, 2 rejected |
| `sft15/L0_AB_deadlock_prepare_sandwich_station_s016.mp4` | sft15 | L0 AB | goal no, strict no, 2 rejected |
| `sft15/L0_AB_recover_distribute_chicken_s066.mp4` | sft15 | L0 AB | goal yes, strict no, 1 rejected |
| `sft15/L0_AB_success_meat_skewer_assembly_s012.mp4` | sft15 | L0 AB | goal yes, strict yes, 0 rejected |
| `sft15/L0_AB_success_prepare_cheese_station_s074.mp4` | sft15 | L0 AB | goal yes, strict yes, 0 rejected |
| `sft15/L0_AC_deadlock_serve_meal_juice_s078.mp4` | sft15 | L0 AC | goal no, strict no, 0 rejected |
| `sft15/L0_AC_success_prepare_sandwich_station_s156.mp4` | sft15 | L0 AC | goal yes, strict yes, 0 rejected |

`public_demos_rl.zip`

| 파일 | 모델 | 팀 | 결과 |
|---|---|---|---|
| `rl/L0_AA_budget_garnish_cake_s004.mp4` | rl | L0 AA | goal no, strict no, 2 rejected |
| `rl/L0_AA_deadlock_serve_meal_juice_s019.mp4` | rl | L0 AA | goal no, strict no, 0 rejected |
| `rl/L0_AA_recover_hot_dog_setup_s005.mp4` | rl | L0 AA | goal yes, strict no, 1 rejected |
| `rl/L0_AA_success_beverage_organization_s041.mp4` | rl | L0 AA | goal yes, strict yes, 0 rejected |
| `rl/L0_AA_success_cluster_items_for_clearing_s012.mp4` | rl | L0 AA | goal yes, strict yes, 0 rejected |
| `rl/L0_AB_budget_garnish_cake_s008.mp4` | rl | L0 AB | goal no, strict no, 2 rejected |
| `rl/L0_AB_deadlock_serve_meal_juice_s038.mp4` | rl | L0 AB | goal no, strict no, 0 rejected |
| `rl/L0_AB_recover_prepare_cheese_station_s014.mp4` | rl | L0 AB | goal yes, strict no, 1 rejected |
| `rl/L0_AB_success_arrange_bread_bowl_s120.mp4` | rl | L0 AB | goal yes, strict yes, 0 rejected |
| `rl/L0_AB_success_distribute_chicken_s006.mp4` | rl | L0 AB | goal yes, strict yes, 0 rejected |
| `rl/L0_AB_success_meat_skewer_assembly_s132.mp4` | rl | L0 AB | goal yes, strict yes, 0 rejected |
| `rl/L0_AB_success_prepare_sandwich_station_s016.mp4` | rl | L0 AB | goal yes, strict yes, 0 rejected |
| `rl/L0_AC_deadlock_hot_dog_setup_s110.mp4` | rl | L0 AC | goal no, strict no, 0 rejected |
| `rl/L0_AC_success_prepare_sandwich_station_s116.mp4` | rl | L0 AC | goal yes, strict yes, 0 rejected |
| `rl/L1-v5_AA_budget_garnish_cake_s004.mp4` | rl | L1-v5 AA | goal no, strict no, 2 rejected |
| `rl/L1-v5_AA_deadlock_serve_meal_juice_s019.mp4` | rl | L1-v5 AA | goal no, strict no, 0 rejected |
| `rl/L1-v5_AA_reach-fail_cluster_items_for_clearing_s082.mp4` | rl | L1-v5 AA | goal no, strict no, 2 rejected |
| `rl/L1-v5_AA_reach-recover_hot_dog_setup_s025.mp4` | rl | L1-v5 AA | goal yes, strict no, 1 rejected |
| `rl/L1-v5_AA_recover_prepare_cheese_station_s097.mp4` | rl | L1-v5 AA | goal yes, strict no, 1 rejected |
| `rl/L1-v5_AA_success_arrange_bread_bowl_s080.mp4` | rl | L1-v5 AA | goal yes, strict yes, 0 rejected |
| `rl/L1-v5_AA_success_beverage_organization_s041.mp4` | rl | L1-v5 AA | goal yes, strict yes, 0 rejected |
| `rl/L1-v5_AB_budget_garnish_cake_s008.mp4` | rl | L1-v5 AB | goal no, strict no, 2 rejected |
| `rl/L1-v5_AB_deadlock_serve_meal_juice_s038.mp4` | rl | L1-v5 AB | goal no, strict no, 0 rejected |
| `rl/L1-v5_AB_reach-fail_arrange_bread_bowl_s061.mp4` | rl | L1-v5 AB | goal no, strict no, 2 rejected |
| `rl/L1-v5_AB_reach-fail_meat_skewer_assembly_s053.mp4` | rl | L1-v5 AB | goal no, strict no, 1 rejected |
| `rl/L1-v5_AB_reach-recover_cluster_items_for_clearing_s105.mp4` | rl | L1-v5 AB | goal yes, strict no, 2 rejected |
| `rl/L1-v5_AB_recover_hot_dog_setup_s010.mp4` | rl | L1-v5 AB | goal yes, strict no, 1 rejected |
| `rl/L1-v5_AB_success_distribute_chicken_s026.mp4` | rl | L1-v5 AB | goal yes, strict yes, 0 rejected |
| `rl/L1-v5_AB_success_distribute_chicken_s046.mp4` | rl | L1-v5 AB | goal yes, strict yes, 0 rejected |
| `rl/L1-v5_AB_success_meat_skewer_assembly_s012.mp4` | rl | L1-v5 AB | goal yes, strict yes, 0 rejected |
| `rl/L1-v5_AB_success_prepare_cheese_station_s075.mp4` | rl | L1-v5 AB | goal yes, strict yes, 0 rejected |
| `rl/L1-v5_AC_reach-fail_beverage_organization_s042.mp4` | rl | L1-v5 AC | goal no, strict no, 3 rejected |
| `rl/L1-v5_AC_success_prepare_sandwich_station_s116.mp4` | rl | L1-v5 AC | goal yes, strict yes, 0 rejected |
| `official_SFT-150_vs_rl/L0_AA_cluster_items_for_clearing_s062.mp4` | official SFT-150, then rl | L0 AA | SFT-150: goal no, strict no, 0 rejected; rl: goal yes, strict yes, 0 rejected |
| `official_SFT-150_vs_rl/L0_AB_arrange_bread_bowl_s040.mp4` | official SFT-150, then rl | L0 AB | SFT-150: goal no, strict no, 0 rejected; rl: goal yes, strict yes, 0 rejected |
| `official_SFT-150_vs_rl/L0_AB_distribute_chicken_s067.mp4` | official SFT-150, then rl | L0 AB | SFT-150: goal no, strict no, 1 rejected; rl: goal yes, strict yes, 0 rejected |
| `official_SFT-150_vs_rl/L1-v5_AA_garnish_cake_s044.mp4` | official SFT-150, then rl | L1-v5 AA | SFT-150: goal no, strict no, 1 rejected; rl: goal yes, strict yes, 0 rejected |
| `official_SFT-150_vs_rl/L1-v5_AB_cluster_items_for_clearing_s085.mp4` | official SFT-150, then rl | L1-v5 AB | SFT-150: goal no, strict no, 0 rejected; rl: goal yes, strict yes, 0 rejected |
| `official_SFT-150_vs_rl/L1-v5_AB_meat_skewer_assembly_s012.mp4` | official SFT-150, then rl | L1-v5 AB | SFT-150: goal no, strict no, 3 rejected; rl: goal yes, strict yes, 0 rejected |
| `official_SFT-150_vs_rl/L1-v5_AB_prepare_sandwich_station_s176.mp4` | official SFT-150, then rl | L1-v5 AB | SFT-150: goal no, strict no, 1 rejected; rl: goal yes, strict yes, 0 rejected |
| `official_SFT-150_vs_rl/L1-v5_AC_prepare_cheese_station_s074.mp4` | official SFT-150, then rl | L1-v5 AC | SFT-150: goal no, strict no, 2 rejected; rl: goal yes, strict yes, 0 rejected |

</details>

## 결과

strict 성공률 / goal 달성률(%)이에요. strict 성공은 거절된 호출 없이 목표를 달성했다는 뜻이에요. 평가 에피소드는 모두 학습에 없는 작업 10개에서 나왔어요. 팀 표기: A = Panda,
B = GR1, C = UR5e. AA는 100편이고, AB와 AC는 AA의 시작 상태마다 coordinator를 바꿔 두 번씩 돌려 200편이에요.

| 정책 | 시연 수 | L0 AA | L0 AB | L0 AC | L1-v5 AA | L1-v5 AB | L1-v5 AC |
|---|---|---|---|---|---|---|---|
| sft15 (RL 시작점) | 615 | 40.0 / 51.0 | 45.5 / 59.0 | 42.0 / 55.0 | 29.0 / 41.0 | 17.5 / 27.5 | 32.5 / 45.5 |
| SFT-30 (RoboTalk) | 작업당 30 | 53.0 / 62.0 | 51.5 / 62.0 | 55.0 / 62.0 | – | – | – |
| SFT-150 (RoboTalk) | 작업당 150 | 61.5 / 68.0 | 61.8 / 70.0 | 62.0 / 69.5 | 45.0 / 51.0 | 30.5 / 38.3 | 52.0 / 58.5 |
| **rl** (sft15 + 90 update) | 615 | **67.0 / 74.7** | **66.8 / 74.2** | **67.0 / 73.5** | **47.0 / 51.0** | **40.8 / 47.5** | **54.0 / 58.5** |

같은 가중치를 여러 번 평가한 칸은 평균이에요(횟수와 strict 범위: SFT-150 L0 AA 2회, 61.0–62.0; SFT-150 L0 AB 2회, 61.5–62.0; SFT-150 L1-v5 AB 2회, 30.0–31.0; rl L0 AA 3회, 66.0–68.0; rl L0 AB 3회, 65.5–68.0; rl L1-v5 AB 2회, 39.5–42.0). 나머지 칸은 한 번 잰 값이에요. "–"는 이 평가 설정으로 측정하지 않은 칸이에요.
L1-v5는 로봇 카드 없이 평가했어요. SFT-30과 SFT-150은 RoboTalk이 공개한 adapter를 같은 방법으로 평가한 값이에요.

- rl은 여섯 설정 모두에서 sft15보다 strict 성공률이 크게 높아요. 차이는 +18.0~+27.0 %p이고, 95 % 구간이 모두 0보다 커요(예: L1-v5 AB +23.3 [+15.0, +31.8]).
- SFT-150과의 차이는 L1-v5 AB에서 가장 커요(+10.3 [+2.5, +18.3] %p). 나머지 다섯 설정(L0 전체, L1-v5 AA와 AC)에서는 95 % 구간이 0을 포함해요.
- 학습은 seed 하나로 한 번만 했어요.

strict 성공률의 차이(%p)와 95 % 구간이에요. 장면 100개를 10,000번 다시 뽑은 bootstrap이고, 반복 평가와 AB·AC의 두 편은 장면별로 먼저 평균했어요.

| 설정 | rl − sft15 | rl − SFT-150 |
|---|---|---|
| L0 AA | +27.0 [+15.0, +38.7] | +5.5 [−5.5, +16.0] |
| L0 AB | +21.3 [+9.5, +32.7] | +5.1 [−5.1, +15.0] |
| L0 AC | +25.0 [+13.5, +36.5] | +5.0 [−5.5, +15.0] |
| L1-v5 AA | +18.0 [+7.0, +29.0] | +2.0 [−9.0, +13.0] |
| L1-v5 AB | +23.3 [+15.0, +31.8] | +10.3 [+2.5, +18.3] |
| L1-v5 AC | +21.5 [+11.0, +32.0] | +2.0 [−8.0, +12.0] |

이 숫자는 모두 `ptxas` 13.1 환경에서 쟀어요(아래 "점수 재현").

## 학습 과정

checkpoint별 heldout 점수예요(L0, strict / goal, %, checkpoint마다 첫 평가).

| Update | L0 AA | L0 AB |
|---|---|---|
| 50 | 64.0 / 72.0 | 62.0 / 69.5 |
| 60 | 62.0 / 67.0 | 66.0 / 71.0 |
| 70 | 59.0 / 71.0 | 61.5 / 72.5 |
| 80 | 56.0 / 67.0 | 56.5 / 67.0 |
| **90 (공개 adapter)** | **68.0 / 75.0** | **65.5 / 72.5** |

u90은 이 heldout 점수를 보고 골랐어요. 그래서 공개 모델의 점수는 다소 높게 나왔을 수 있어요.

학습 중 strict 성공률을 최근 10 update 평균으로 그렸어요(update마다 rollout 64편). heldout 작업이 아니라 **학습 조건**에서, 답을 표집하면서(temperature 1) 잰 값이에요.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#2563eb"}}}}%%
xychart-beta
    title "Training conditions, mean of the last 10 updates"
    x-axis "RL update" 10 --> 90
    y-axis "strict success (%)" 50 --> 100
    line [58.9, 64.2, 65.8, 67.0, 69.8, 72.2, 74.8, 76.7, 75.8, 73.9, 75.5, 75.0, 75.6, 75.6, 75.9, 75.2, 76.4, 77.7, 77.5, 79.8, 81.4, 82.0, 80.5, 78.4, 77.3, 78.3, 76.9, 77.0, 76.1, 76.4, 73.1, 72.2, 72.7, 76.4, 76.7, 77.2, 78.8, 77.8, 80.5, 79.1, 80.2, 81.9, 82.7, 80.3, 81.4, 82.2, 81.4, 81.6, 80.6, 82.7, 84.4, 84.2, 84.4, 84.8, 84.2, 83.6, 82.3, 81.7, 83.4, 83.0, 83.1, 83.0, 84.8, 85.5, 85.6, 84.4, 86.7, 87.7, 84.7, 85.3, 82.3, 82.7, 82.8, 83.0, 83.9, 85.9, 84.8, 84.2, 85.0, 83.6, 86.1]
```

## 점수 재현

추론 서버는 Triton으로 GPU 커널을 컴파일하고, Triton은 NVIDIA의 어셈블러 `ptxas`를 불러요. 결과는 `ptxas` 13.1 설정(CUDA 13.1의 13.1.115를 `TRITON_PTXAS_PATH`로 지정, 새 빈
캐시)에서 냈어요. `ptxas` 버전이 다르면 점수가 달라질 수 있으니 이 설정으로 평가해 주세요. 이 설정에서 같은 checkpoint를 다시 평가하면 strict가 0~3%p 안에서 나왔어요.

**(A) Docker.** NVIDIA PyTorch 26.02 이미지 `nvcr.io/nvidia/pytorch:26.02-py3`을 썼어요(amd64 digest
`sha256:4e00bc7a955f8f6f88d53397b0c604a74ae5b4e9a7cd2b1be810052b86694717`). 맞는 `ptxas`와 `uv`가 이미 들어 있어요.

```bash
docker run --gpus all --ipc=host -it -v "$PWD":/work -w /work nvcr.io/nvidia/pytorch:26.02-py3
# 컨테이너 안에서:
apt-get update && apt-get install -y linux-libc-dev libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglx-mesa0
git clone https://github.com/sojeongrhee/RoboTalk-RLVR
cd RoboTalk-RLVR
scripts/00_setup_env.sh sim vllm_eval
scripts/01_install_robotalk.sh
scripts/02_download_data.sh model
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
```

**(B) 직접 설치.** 아래 "설치"대로 설치하고 CUDA 13.1의 `ptxas`를 준비해요. CUDA Toolkit 13.1.1에 들어 있어요([내려받기](https://developer.nvidia.com/cuda-toolkit-archive)).
그 toolkit의 컴파일러 묶음(30 MB, root 권한 필요 없음)만 받아도 돼요.

```bash
mkdir -p .cache/cuda-13.1
curl -L https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-13.1.115-archive.tar.xz | tar xJ -C .cache/cuda-13.1 --strip-components=1
export TRITON_PTXAS_PATH=$PWD/.cache/cuda-13.1/bin/ptxas
```

**두 방법 모두** 새 빈 커널 캐시로 시작해요. 예전 캐시에 있는 커널은 다른 `ptxas`로 만든 것이라도 그대로 다시 쓰이기 때문이에요.

```bash
export RLVR_CACHE=$PWD/.cache/ptxas-13.1     # 아직 없는 폴더
export TRITON_CACHE_DIR=$RLVR_CACHE/triton   # 평가 스크립트가 쓰는 폴더
```

Triton이 실제로 쓰는 `ptxas`를 확인해요. release 13.1, V13.1.115가 나와야 해요.

```bash
envs/vllm_eval/bin/python -c "
import subprocess
from triton import knobs
ptxas = knobs.nvidia.ptxas.path
print(ptxas)
print(subprocess.check_output([ptxas, '--version'], text=True))"
```

같은 셸에서 평가를 돌려요. 끝난 뒤 컴파일된 커널이 모두 `.version 9.1`(CUDA 13.1)인지 확인해요.

```bash
scripts/30_eval_l0.sh AB sojeongrhee/robotalk-rlvr/rl
grep -rhm1 '^\.version' --include='*.ptx' $TRITON_CACHE_DIR | sort | uniq -c
```

학습 rollout과 평가는 vLLM 버전이 달라요. rollout은 0.30.0, 평가는 모두 0.27.1이에요.

## 필요한 것

- Linux x86_64, [uv](https://docs.astral.sh/uv/), git, C 컴파일러와 커널 헤더(`linux-libc-dev`), Mesa EGL 라이브러리(`libegl-mesa0`, 평가의 소프트웨어 렌더링).
- RL: GPU 2장. 우리 run은 H200 2장(NVIDIA 드라이버 580)에서 최대 122 GiB와 115 GiB를 썼어요. SFT: GPU 2장. 평가: 약 32 GB GPU 1장.
- CPU 코어: RL은 32개 이상(시뮬레이터 프로세스 32개), 평가는 12~16개.
- 디스크: 환경, 주방 asset, 기본 모델, 데이터에 약 65 GB. RL은 update마다 약 0.4 GB가 더 필요해요.

| 단계 | 시간 (H200 2장) |
|---|---|
| RL 90 update | 약 14.5시간 = 29 GPU·시간 |
| L0 평가 AB 200편, GPU 1장 | 약 13분 |
| L1-v5 평가 AB 200편, GPU 1장 | 약 17분 |

## 설치

```bash
git clone https://github.com/sojeongrhee/RoboTalk-RLVR
cd RoboTalk-RLVR
scripts/00_setup_env.sh             # envs/ 에 가상 환경 네 개
scripts/01_install_robotalk.sh      # third_party/robotalk 에 RoboTalk f853248, 주방 asset (10 GB 다운로드)
scripts/02_download_data.sh         # 기본 모델과 필요한 데이터 파일 (데이터셋 버전 v1.0)
scripts/90_quick_tests.sh           # 설치 확인 (CPU, 약 1분)
```

평가만 할 때는 `scripts/00_setup_env.sh sim vllm_eval`과 `scripts/02_download_data.sh model`이면 충분해요. 경로는 환경 변수로 바꿔요. 변수 목록은
`scripts/common.sh`에 있어요. 추론 서버는 우리 run과 같이 RL rollout에 vLLM 0.30.0, 모든 평가에 vLLM 0.27.1을 써요.

데이터는 파일 약 2,000개를 받아요. Hugging Face가 로그인하지 않은 요청 수를 제한하면 스크립트가 기다렸다가 이어서 받아요. 미리 로그인하면 제한이 늘어요. 중간에 멈춰도 다시 실행하면 이어서 받아요.

## 데이터 → SFT → RL → 평가 → 데모

```bash
scripts/10_select_sft15.sh                                # 선택 사항: 615개를 다시 골라 data/sft15_ids.json과 비교
scripts/11_render_sft_data.sh                             # 공개된 이미지로 학습용 폴더 만들기
scripts/12_train_sft15.sh runs/sft15                      # SFT
scripts/20_train_rl.sh runs/sft15 runs/rl                 # RL 90 update, 결과: runs/rl/final_adapter
scripts/30_eval_l0.sh AB runs/rl/final_adapter            # L0 평가: AA, AB, AC
scripts/30_eval_l0.sh AB sojeongrhee/robotalk-rlvr/rl       # Hugging Face adapter: 저장소/하위 폴더
scripts/31_eval_l1v5.sh AB none runs/rl/final_adapter     # L1-v5 평가: 카드 없음(none) 또는 있음(card)
scripts/40_summarize.sh                                   # 평가 요약표
scripts/50_make_demo.sh runs/eval/<RUN>/episodes/g000_a0/e0
```

공개한 sft15 adapter는 RoboTalk이 배포한 이미지로 학습했어요. `scripts/11_render_sft_data.sh render`는 공식 궤적을 시뮬레이터에서 다시 재생해 관측 이미지를
새로 만들어요. 궤적 49개(2,184장)로 비교했더니 70 %는 배포된 파일과 똑같고 25 %는 렌더링 잡음만큼만 달랐어요. 나머지 5 %는 모두 5개 궤적에서 나왔고,
로봇이 선 자리가 달라요. RoboCasa가 주방 일부를 seed 없이 뽑기 때문으로 보여요.

## 보상

x_t는 cycle t 직전의 RoboTalk 기호 상태, T는 cycle 수예요.

```
Psi(x)  = 0.25 open(x) + 0.75 Phi(x)          open: 시작 대화 두 단계 중 끝낸 비율
                                              Phi:  시작할 때 안 된 목표 조건들의 평균 진행도
q_t     = cycle t 전까지 팀에 거절된 호출이 없으면 1, 있으면 0
Xi_t    = 0.5 Psi(x_t) + 0.1 q_t
r_t     = Xi_{t+1} - Xi_t - 0.1 rep_t + S 1[t = T-1]
R'      = S + 0.5 (Psi_T - Psi_0) + 0.1 (q_T - q_0) - 0.1 sum_t rep_t
```

S는 strict 성공(0 또는 1)이에요. rep_t는 상태가 안 바뀌었는데 같은 로봇이 최근 4번 안에 한 메시지·관측·기다리기를 되풀이한 횟수예요. advantage는 에피소드의
R'에서 같은 시작 상태의 다른 7편 평균을 뺀 값이고, 그 에피소드의 모든 결정이 같은 값을 받아요. 자세한 식(가중치, 크기 상한, 손실)은 영어 README에 있어요.

## L1-v5

L1-v5가 추가하는 것은 하나예요. RoboTalk이 받아들인 집기·놓기마다, 그 로봇 팔이 충돌 없이 목표에 닿는 자세가 있는지 찾아요. 지금 선 자리 주변 20곳과 RoboTalk
이동 함수가 고르는 자리 주변 20곳에서 찾고, 없으면 호출을 되돌리고 거절해요. 원본 판정(조건, 목표, 메시지, 시간)은 그대로예요. 규칙 해시는 `e2d3e6b7abf19420`이고,
규칙·평가 세트·카드·코드가 `robotalk_rlvr/l1/freeze.json`과 같을 때만 평가가 시작돼요.

## 원본 RoboTalk과의 관계

RoboTalk f853248을 수정 없이 사용하고, 팀 구성 확장 등 네 기능은 이 저장소의 코드로 구현했다.

| 기능 | 파일 | 방법 |
|---|---|---|
| GR1(B)·UR5e(C) 팀 | `robotalk_rlvr/compat/robots.py`, `robot_models.py` | 작업 환경, 궤적 실행기, 도구 실행기를 상속 |
| 결정 ID 기록 | `robotalk_rlvr/compat/harness.py` | 에피소드가 끝난 뒤 정책의 요청 기록에서 결과에 적음 |
| 추론 장애 처리 | `robotalk_rlvr/compat/harness.py` | 원본 harness를 그대로 통과하는 예외 클래스: 정책의 거절로 세지 않고 에피소드를 끝냄 |
| 같은 초기 상태 재현 | `robotalk_rlvr/compat/scene.py` | 장면 생성의 난수를 고정. 함수 두 개를 실행 중에 감쌈(학습 때만) |

공개 adapter(`sft15/`, `rl/`)를 불러오는 법, 시험 목록, 라이선스, 인용은 [영어 README](README.md)에 있어요.
