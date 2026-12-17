#!/usr/bin/env bash
# Install into this checkout only. No system Python or ROS changes.
set -eo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
course="$repo/.course"
export PATH="$HOME/.local/bin:$PATH"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
export PYTHONNOUSERSITE=1
for cmd in uv git curl sha256sum; do
  command -v "$cmd" >/dev/null || { echo "Missing $cmd. See README.md" >&2; exit 1; }
done
cd "$repo"
sha256sum --check --quiet weights.sha256
rev=6ebcef6b1016a73b18d10a312cba8c515a702a4d
if [[ ! -e "$course" ]]; then
  git clone https://github.com/lab-dream/kw_rl_termprj_2026.git "$course"
  git -C "$course" checkout --quiet --detach "$rev"
fi
[[ "$(git -C "$course" rev-parse HEAD)" == "$rev" ]] || { echo "Unexpected .course revision. Install in a fresh checkout." >&2; exit 1; }
git -C "$course" diff --exit-code --quiet HEAD -- || { echo "Official source has local changes. Install in a fresh checkout." >&2; exit 1; }
(
 cd "$course"
 if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.11.18 .venv; fi
 export UV_HTTP_TIMEOUT=180
 uv pip install --python .venv/bin/python -r requirements.lock.txt onnxruntime==1.32.0
 uv pip check --python .venv/bin/python
)
mkdir -p policies
file=policies/k1_stairs_reference.onnx
digest=9412f62431693cbc85a2eda47c0f77511c04a5621bc63c41b074e2abe010d90c
if [[ ! -f "$file" ]]; then
  tmp=$(mktemp policies/reference.XXXXXX)
  trap 'rm -f "$tmp"' EXIT
  curl --fail --silent --show-error --location --retry 3 'https://raw.githubusercontent.com/moon0108/cyclo_mjlab_locomotion/6b0ea1f196e3306c7a9a0feea97c1709b9aa68c6/demo/k1_rev1_locomotion/cyclo_velocity_loco_stairs_k1_rev1_v0/policy/model_14999.onnx' -o "$tmp"
  echo "$digest  $tmp" | sha256sum --check --quiet
  mv "$tmp" "$file"
  trap - EXIT
fi
echo "$digest  $file" | sha256sum --check --quiet
source "$course/activate.sh"
python -m pytest -q tests
cd "$repo/student_trot"
python prepare.py
cd "$repo"
bash run.sh check
echo "Setup complete. Run bash run.sh test before the presentation."
