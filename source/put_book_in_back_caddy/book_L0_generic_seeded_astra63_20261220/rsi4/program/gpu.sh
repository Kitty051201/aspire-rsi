source /data20t/embodied/why/aspire/env.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 PYTHONPATH=$ASPIRE_REPO/src
case $1 in
 cu) export CUDA_VISIBLE_DEVICES=2; p=$ASPIRE_REPO/.venv-curobo/bin/python;;
 sam) export CUDA_VISIBLE_DEVICES=7; p=$ASPIRE_REPO/.venv-sam3/bin/python;;
 dino) export CUDA_VISIBLE_DEVICES=7; p=/data20t/embodied/share/inter-nav/envs/CapNav/bin/python;;
esac
shift
exec $p -u "$@"
