set -e
source /data20t/embodied/why/aspire/runtime/libero-safety/environment.sh
export CUDA_VISIBLE_DEVICES=2 MUJOCO_EGL_DEVICE_ID=2 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
series=C1
if [[ $PWD == */baseline ]]; then series=B0; fi
for i in "$@"; do
  dir=series/$series/development/state_$i
  mkdir -p "$dir"
  timeout --signal=INT "$(($(date -d '2026-12-21 06:22:19 +0800' +%s)-$(date +%s)))s" python -u run.py "$i" >"$dir/run.log" 2>&1
  cat "$dir/outcome.json"
done
