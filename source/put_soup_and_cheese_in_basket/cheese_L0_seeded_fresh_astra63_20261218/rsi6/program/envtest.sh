source /data20t/embodied/why/aspire/runtime/libero-safety/environment.sh
source setup.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export SAM=$ASPIRE_REPO/.venv-sam3/bin/python DINO=/data20t/embodied/share/inter-nav/envs/CapNav/bin/python CU=$ASPIRE_REPO/.venv-curobo/bin/python
export CAP_HARNESS_CUROBO_DISABLE_COLLISION=0
