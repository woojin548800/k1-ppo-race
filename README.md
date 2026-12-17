# K1 강화학습 텀프로젝트 · 전체 코스 실시간 시연

K1이 요철, 계단, 지그재그, 축구공, 낮은 허들과 결승선 뒤 높은 허들을 차례로 통과하는 **자율주행 시연용 코드**입니다. 설치를 마치면 저장소 안에서 **`bash run.sh demo`** 한 줄로 MuJoCo 화면과 공식 점수판이 열리고 주행이 시작됩니다. 매 제어 주기마다 시뮬레이터의 현재 상태로 행동을 계산합니다.

## 1. 조교용 설치 순서

대상은 **Ubuntu 24.04 x86_64 데스크톱과 NVIDIA RTX 3060**입니다. 인터넷과 쓰기 가능한 홈 디렉터리가 필요합니다. 설치와 첫 주행은 발표 전에 마쳐 주세요. 패키지 캐시와 가상환경을 위해 여유 공간 15 GB 이상을 권장합니다.

### GPU와 화면 확인

Ubuntu 그래픽 세션의 터미널에서 실행합니다.

```bash
nvidia-smi
df -h "$HOME"
echo "$DISPLAY"
```

- `nvidia-smi`에 GPU와 드라이버가 표시되어야 합니다. 배포 환경의 PyTorch는 CUDA 13.2를 사용합니다. [NVIDIA 호환성 표](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)에 따른 CUDA 13.x의 최소 드라이버 계열은 580입니다. JIT 컴파일 등에는 더 새 드라이버가 필요할 수 있으므로 아래 실제 주행까지 확인합니다.
- 아래 시스템 패키지가 없을 때만 설치합니다. 드라이버 설치나 교체는 담당자와 상의합니다. 프로젝트 스크립트는 드라이버, ROS 설정, 시스템 Python을 변경하지 않습니다.

```bash
sudo apt update
sudo apt install -y git curl ca-certificates libgl1 libegl1 libglfw3 libglx0 libxrender1 libxext6 libsm6 libgomp1 libglib2.0-0t64 mesa-utils
glxinfo -B
```

`OpenGL renderer`에 NVIDIA가 표시되는지 확인합니다. `llvmpipe`가 나오면 CPU로 그리므로 화면이 크게 느려질 수 있습니다.

### 다운로드와 설치

```bash
cd "$HOME"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version
git clone https://github.com/woojin548800/k1-ppo-race.git
cd "$HOME/k1-ppo-race"
bash install.sh
```

`install.sh`는 14개 가중치의 SHA-256을 검사하고 [수업 저장소의 고정 버전](https://github.com/lab-dream/kw_rl_termprj_2026/tree/6ebcef6b1016a73b18d10a312cba8c515a702a4d)을 `.course/`에 받습니다. `uv`가 **CPython 3.11.18**과 전용 환경 `.course/.venv/`를 준비합니다. 수업의 `requirements.lock.txt`와 `onnxruntime==1.32.0`을 사용합니다.

| 주요 패키지 | 버전 |
| --- | --- |
| torch | 2.15.0 |
| mjlab | 1.2.0 |
| mujoco / mujoco-warp | 3.5.0 / 3.5.0 |
| warp-lang | 1.12.0 |
| onnxruntime | 1.32.0 |

[원본 보행 ONNX](https://github.com/moon0108/cyclo_mjlab_locomotion/blob/6b0ea1f196e3306c7a9a0feea97c1709b9aa68c6/demo/k1_rev1_locomotion/cyclo_velocity_loco_stairs_k1_rev1_v0/policy/model_14999.onnx)를 내려받아 해시를 검증합니다. 공식 테스트를 실행하고 관절 범위와 기준 자세를 읽기 위한 로컬 모델을 생성합니다. 마지막에 GPU 이름, `CUDA tensor check 1.0`, `Controller imports OK`, `Setup complete`가 출력되어야 합니다. 별도 학습이나 가상환경 활성화 명령은 필요하지 않습니다.

### 발표 전 전체 주행 검수

```bash
cd "$HOME/k1-ppo-race"
bash run.sh test
```

화면 없이 한 번 주행합니다. 첫 실행은 Warp 커널 컴파일 때문에 시간이 걸릴 수 있습니다. **`PASS: lap, goal, bonus and zero respawns`**가 뜨면 본 랩 기록, 득점, 보너스, 재시작 0회를 모두 확인한 것입니다. 설치 성공만으로 주행 성공을 보장할 수 없습니다. 다음 단계에서 화면도 한 번 확인합니다.

## 2. 발표 당일 실시간 주행

```bash
cd "$HOME/k1-ppo-race"
bash run.sh demo
```

화면이 열리면 자동 출발합니다. 우측 상단의 공식 점수판과 터미널을 확인합니다. 본 랩 기록이 먼저 나오고 마지막 높은 허들 판정이 이어집니다. **보너스 결과까지 확인한 뒤** 창을 닫습니다.

| 조작 | 동작 |
| --- | --- |
| Space | 일시정지 또는 계속 |
| Enter | 새 주행 시작 |
| 마우스 | 카메라 시점 조정 |
| 창 닫기 | 시연 종료 |

- `demo`와 `test` 모두 환경 1개, `cuda:0`, 출발 위치 잡음 0.05 m, 시작 시드 17123, 넘어지면 해당 시도 종료(`--fall dnf`) 조건입니다. Enter로 새 시도를 시작하면 난수가 진행됩니다. 같은 초기 시드로 다시 시작할 때는 창을 닫고 명령을 다시 실행합니다.
- 매 실행의 콘솔 로그와 공식 결과 CSV는 `logs/`에 저장됩니다. `lap_time_s`는 시뮬레이션 시간입니다. 실제 경과 시간과 다를 수 있습니다. 다른 GPU, 드라이버, 출발 상태에서 결과가 달라질 수 있습니다.
- 개발 PC의 Ubuntu 24.04.5 WSL2 / RTX 4060 Ti에서 확인한 화면 없는 단일 주행 예시는 본 랩 **31.38초**, 득점 1, 보너스 통과 **32.36초**, 벽 충돌 0, 재시작 0입니다. 대여 노트북에서의 실측은 현장 검수가 필요합니다.

## 3. 추가 명령과 문제 해결

| 명령 | 용도 |
| --- | --- |
| `bash run.sh check` | 모델 해시, 모듈, GPU 연산 및 버전 확인 |
| `bash run.sh random` | 시드를 새로 정한 자율주행 화면 실행 |
| `bash run.sh manual` | 공식 보행 ONNX로 수동 조작 연습. K1 Teleop 창을 클릭한 뒤 W 전진, A/D 옆걸음, Q/E 회전, Space 정지, R 일으키기 |

- **CUDA 오류**가 나면 `nvidia-smi`와 `bash run.sh check` 출력을 확인합니다. GPU 메모리가 부족할 때는 중복 실행한 시연 창을 닫습니다. 오류가 계속되면 드라이버 버전과 `logs/`의 마지막 오류를 함께 확인합니다.
- **창이 안 열리면** 로컬 데스크톱 터미널에서 `echo "$DISPLAY"`와 `glxinfo -B`를 확인합니다. 노트북 내장 그래픽으로 표시되면 NVIDIA PRIME 지원 환경에서 아래 명령으로 외장 GPU를 선택할 수 있습니다.

```bash
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia bash run.sh demo
```

- **설치가 끊기면** 인터넷 연결과 디스크 용량을 확인하고 같은 디렉터리에서 `bash install.sh`를 다시 실행합니다. 해시 오류 또는 공식 소스 변경 경고가 있으면 기존 폴더를 보존하고 새 경로에 복제해 재설치합니다.
- **다른 ROS 또는 Conda 환경과 섞이는 경우** 새 터미널에서 실행합니다. 시스템 Python에 패키지를 직접 설치할 필요가 없습니다.

## 4. 구현 범위

- `student_run/inside_driver.py`의 드라이버가 경로와 공 위치에 따라 목표 속도와 방향을 정합니다.
- `student_run/v2_course.py`의 정책이 달리기, 지형 대응, 코너 균형 회복, 허들 도약 및 착지 동작을 구간별로 전환합니다. 공 앞에서는 원본 보행 정책으로 감속하고 `inside_course.py`의 학습된 보정 동작으로 인사이드 킥을 시도합니다.
- `student_run/results/`에는 추론용 actor 가중치 14개가 포함됩니다. 이 저장소는 재학습용 데이터나 옵티마이저 상태를 포함하지 않습니다.
- `student_trot/prepare.py`가 만드는 평지 모델은 관절 정보 참조용입니다. 실제 주행은 `.course/mission/scripts/run_course.py`와 공식 모델, 맵, 심판, 점수판을 그대로 사용합니다. `student_run/v2_seed.py`가 난수 시드를 설정한 뒤 이 공식 실행기를 호출합니다.
