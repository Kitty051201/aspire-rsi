source start.sh
export CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$ASPIRE_REPO/src HF_HUB_OFFLINE=1
if [[ $1 == sam ]];then exe=$ASPIRE_REPO/.venv-sam3/bin/python;else exe=/data20t/embodied/share/inter-nav/envs/CapNav/bin/python;fi
exec "$exe" -u vision.py "$@"
