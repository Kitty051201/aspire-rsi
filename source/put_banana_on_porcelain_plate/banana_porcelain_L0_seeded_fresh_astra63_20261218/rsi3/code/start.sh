source ../env.sh
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=$ASPIRE_REPO/src
start_task(){
 port=$1;shift
 if ss -lnt | grep -q ":$port ";then echo occupied;return;fi
 nohup "$@" >$port.tmp 2>&1 </dev/null & echo $! >$port.pid
}
case $1 in
vision)
start_task 12412 env HF_HOME=/data20t/embodied/share/inter-nav/huggingface CUDA_VISIBLE_DEVICES=1 /data20t/embodied/share/inter-nav/envs/CapNav/bin/python "$2/dino.py"
start_task 12414 env CUDA_VISIBLE_DEVICES=1 $ASPIRE_REPO/.venv-sam3/bin/python -c "import torch,random,numpy;torch.manual_seed(0);random.seed(0);numpy.random.seed(0);from cap_harness.providers.sam3.service import main;main()" --port 12414;;
plan)
start_task 12418 env CUDA_VISIBLE_DEVICES=0 $ASPIRE_REPO/.venv-curobo/bin/python "$2/planner.py";;
esac
