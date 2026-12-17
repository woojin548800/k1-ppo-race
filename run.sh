#!/usr/bin/env bash
set -eo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
course="$repo/.course"
mode=${1:-demo}
if [[ $# -gt 1 ]]; then echo 'Usage: bash run.sh [check|test|demo|random|manual]' >&2; exit 2; fi
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ! -s "$repo/student_trot/results/flat.mjb" || ! -x "$course/.venv/bin/python" ]]; then
  echo "Run bash install.sh first." >&2; exit 1
fi
cd "$repo"
sha256sum --check --quiet weights.sha256
echo "9412f62431693cbc85a2eda47c0f77511c04a5621bc63c41b074e2abe010d90c  policies/k1_stairs_reference.onnx" | sha256sum --check --quiet
source "$course/activate.sh"
set -u
export PYTHONPATH="$repo/student_run:$repo/student_trot"
export TURNAT=7.50 SWITCH=.90 CORNER1=.96 ENTRY=240 JUMP=320 AIM=.003 APPROACH=.45 PUSH_IN=.57
export CLOSE_SPEED=.48 CLOSE_TURN=1.42 TURN=640 BANK=80 ZIG=.67 CORNER=1.03 BANKCAP=2.25 LIFT=.45 ALIGN=1
export LOW_MODEL=athlete2 ATHLETE_STEP=200 BEND_STEP=320 BAR_STEP=240
export FIRST_STEP=80 FIRST_SCALE=1 FIRST_GUARD=0 LATER_GAIN=.04 RISE_STEP=120 RISE_TRIGGER=.10
export END_RUN=0 END_JUMP=200 END_MIX=.25 END_TRIGGER=0
export V2_JUMP_FOLDER=v2_vault V2_AIR=200 V2_STEP=0 V2_SUPPORT=0 V2_ALIGN=0
export INSIDE_MODEL=inside2/model_560.pt INSIDE_DEG=90 V2_SEED=17123
case "$mode" in
  check)
    python - <<'PY'
import sys, torch
from importlib.metadata import version
assert sys.version_info[:2] == (3,11), sys.version
for package in ("torch","mjlab","mujoco","mujoco-warp","warp-lang","onnxruntime"):
    print(package,version(package))
if not torch.cuda.is_available():
    sys.exit("CUDA unavailable. Check nvidia-smi, driver and README.")
print("GPU",torch.cuda.get_device_name(0), "CUDA",torch.version.cuda)
print("CUDA tensor check",torch.ones(1,device="cuda:0").item())
import v2_course, inside_driver
print("Controller imports OK")
PY
    exit 0 ;;
  demo|test|manual) ;;
  random) export V2_SEED=$(( RANDOM * 32768 + RANDOM )) ;;
  *) echo 'Usage: bash run.sh [check|test|demo|random|manual]' >&2; exit 2 ;;
esac
logdir="$repo/logs"
mkdir -p "$logdir"
prefix="$logdir/$(date +%Y%m%d_%H%M%S)_${mode}_$$"
args=(--device cuda:0 --csv "$prefix.csv")
if [[ "$mode" == manual ]]; then
  args+=(--teleop --onnx "$repo/policies/k1_stairs_reference.onnx" --fall respawn)
else
  args+=(--fall dnf --spawn-noise 0.05 --policy "$repo/student_run/v2_course.py:make_policy" --driver "$repo/student_run/inside_driver.py:make_driver")
fi
if [[ "$mode" == test ]]; then args+=(--no-viewer --runs 1); fi
echo "K1 $mode | seed $V2_SEED | $prefix.csv"
python -u "$repo/student_run/v2_seed.py" "${args[@]}" 2>&1 | tee "$prefix.log"
if [[ "$mode" == test ]]; then
  python - "$prefix.csv" <<'PY'
import csv,sys
with open(sys.argv[1], encoding="utf-8-sig") as f:
    rows=list(csv.DictReader(f))
if len(rows)!=1: sys.exit("Expected one official record")
r=rows[0]
print({k:r[k] for k in ('status','lap_time_s','goal_scored','bonus','respawns','fail_reason')})
if not r['lap_time_s'] or r['goal_scored']!='1' or r['bonus']!='1' or int(r['respawns']):
    sys.exit("Run ended without a clean lap and both mission scores. Check the CSV.")
print('PASS: lap, goal, bonus and zero respawns')
PY
fi
