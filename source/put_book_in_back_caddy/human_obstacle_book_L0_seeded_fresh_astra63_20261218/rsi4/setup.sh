source /data20t/embodied/why/aspire/runtime/libero-safety/environment.sh
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CAP=/data20t/embodied/share/inter-nav/envs/CapNav
export DINO=$(echo /data20t/embodied/share/inter-nav/huggingface/hub/*grounding-dino-base/snapshots/*)
export C=$ASPIRE_REPO/third_party/curobo/curobo

