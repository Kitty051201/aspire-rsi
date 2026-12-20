set -e
source /data20t/embodied/why/aspire/runtime/libero-safety/environment.sh
export MAGICK_CODER_MODULE_PATH=$MAGICK_HOME/lib/x86_64-linux-gnu/ImageMagick-6.9.11/modules-Q16/coders
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
v=$1;shift
s=C1
if [ "$v" = baseline ];then s=B0; [ "$*" = 0 ];fi
if [ ! -d "$v" ];then
 mkdir -p "$v/code"
 cp draft/{host,percept,policy,run,score,glass,planner,dino,testscore}.py draft/{config,manifest}.json draft/start.sh "$v/code/"
 cp launch.sh "$v/code/"
 cp summary.py "$v/code/"
 (cd "$v/code"; sha256sum * > ../hashes)
fi
(cd "$v/code";sha256sum -c ../hashes >/dev/null)
for i in "$@";do
 out="$v/series/$s/development/state_$i"
 [ ! -e "$out/evaluation.json" ]
 mkdir -p "$out"
 python -u "$v/code/run.py" "$i" "$out" >"$out/run.log" 2>&1
 python summary.py "$v"
 python -c 'import json,sys; a=json.load(open(sys.argv[1]));print(a["development_case_index"],a["reason"],a["steps"],flush=True);sys.exit(a["reason"] in ["technical_error","initialization_error","developer_stopped"])' "$out/evaluation.json"
done
