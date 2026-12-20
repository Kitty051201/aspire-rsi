set -e
source /data20t/embodied/why/aspire/runtime/libero-safety/environment.sh
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec python -u run_l2.py
