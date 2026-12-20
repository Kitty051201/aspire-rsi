set -eu
cd /data20t/embodied/why/aspire/put_both_moka_pots_on_stove/moka_L0_seeded_fresh_astra63_20261218
source /data20t/embodied/why/aspire/runtime/libero-safety/environment.sh
export CUDA_VISIBLE_DEVICES=6 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MAGICK_CODER_MODULE_PATH=$MAGICK_HOME/lib/x86_64-linux-gnu/ImageMagick-6.9.11/modules-Q16/coders; 
exec 9>.simlock
flock -n 9
v=$1; shift
if [[ "$v" == baseline ]];then [[ "$*" == 0 ]]; tag=B0;else [[ "$v" =~ ^rsi([1-9]|1[0-9]|20)$ ]]; tag=C1;fi
[[ $(date +%s) -lt 1797648108 ]]
if [[ ! -e "$v/code" ]]; then
 mkdir -p "$v/code"
 cp host.py service.py cu.py sensing.py policy.py runner.py extended.bddl cases.json protocol.json notes.txt start.sh "$v/code/"
 (cd "$v/code";sha256sum * >sha256)
 chmod a-w "$v/code/"*
fi
for i in "$@";do
 [[ "$i" =~ ^[0-9]$ ]]
 dir="$v/series/$tag/development/state_$i"
 [[ ! -f "$dir/evaluation.json" ]] || continue
 mkdir -p "$dir"
 (cd "$v/code"; sha256sum -c sha256 >/dev/null)
 left=$((1797648108-$(date +%s)))
 [[ $left -gt 30 ]]
 timeout -k 3 "$((left-4))" python -Bu "$v/code/runner.py" "$i" >"$dir/run.log" 2>&1
 grep -q '"result": "invalid"' "$dir/evaluation.json" && exit 2
done
exit 0
