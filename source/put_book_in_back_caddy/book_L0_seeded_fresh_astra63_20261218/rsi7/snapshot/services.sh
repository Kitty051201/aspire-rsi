set -eu
source start.sh
umask 077
if [ ! -f .key ];then head -c 32 /dev/urandom >.key;fi
left=$(( $(date -d '2026-12-19 06:29:49 UTC' +%s) - $(date +%s) ))
test "$left" -gt 0
for a in "$@";do
if [[ $a == cu ]];then cmd=(bash cu.sh planner.py);else cmd=(bash vision.sh "$a");fi
nohup timeout "$left" "${cmd[@]}" > "$a.tmp" 2>&1 </dev/null & echo $! > "$a.pid"
done
