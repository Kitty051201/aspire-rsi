set -eu
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONPATH=$ASPIRE_REPO/src
case "$1" in
dino) bin=/data20t/embodied/share/inter-nav/envs/CapNav/bin/python; export CUDA_VISIBLE_DEVICES=1;;
sam) bin=$ASPIRE_REPO/.venv-sam3/bin/python; export CUDA_VISIBLE_DEVICES=1;;
plan) bin=$ASPIRE_REPO/.venv-curobo/bin/python; export CUDA_VISIBLE_DEVICES=0;;
esac
nohup "$bin" -u server.py "$1" > "$1.tmp" 2>&1 </dev/null & echo $! > "$1.pid"

