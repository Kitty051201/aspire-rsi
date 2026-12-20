source setup.sh
export CUDA_VISIBLE_DEVICES=7 PYTHONPATH='' HF_HUB_OFFLINE=1
exec /data20t/embodied/share/inter-nav/envs/CapNav/bin/python -u draft/dino.py
