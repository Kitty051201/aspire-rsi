set -eu
source /data20t/embodied/why/aspire/runtime/libero-safety/environment.sh
source env.sh
v=$1;shift
left=$(( $(date -ud '2026-12-18T23:06:12Z' +%s) - $(date +%s) ))
(( left > 0 ))
if [[ "$v" != baseline ]]; then [[ $v =~ ^rsi([1-9]|1[0-9]|20)$ ]]; fi
if ! test -d "$v"; then
 mkdir "$v"
 cp boot.py host.py repair.py client.py runner.py policy.py depth.py plan.py dino.py configs.json env.sh change.txt environment.json serve.sh launchplan.sh deploy.sh "$v/"
 (cd "$v";sha256sum *.py *.sh configs.json environment.json change.txt > manifest)
fi
cd "$v"
sha256sum --quiet -c manifest
exec timeout -k 10 "$left" python -u runner.py "$@"
