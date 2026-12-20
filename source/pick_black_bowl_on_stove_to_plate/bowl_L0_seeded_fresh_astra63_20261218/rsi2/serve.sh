source /data20t/embodied/why/aspire/runtime/libero-safety/environment.sh
source env.sh
export CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$ASPIRE_REPO/src
timeout -k 15 $(( $(date -ud '2026-12-18T23:06:12Z' +%s) - $(date +%s) )) /data20t/embodied/share/inter-nav/envs/CapNav/bin/python -u dino.py > dino.tmp 2>&1 &
echo $! > dino.pid
timeout -k 15 $(( $(date -ud '2026-12-18T23:06:12Z' +%s) - $(date +%s) )) $ASPIRE_REPO/.venv-sam3/bin/python -u -m cap_harness.providers.sam3.service --port 12414 --checkpoint "$CAP_HARNESS_SAM3_CHECKPOINT" > sam.tmp 2>&1 &
echo $! > sam.pid
