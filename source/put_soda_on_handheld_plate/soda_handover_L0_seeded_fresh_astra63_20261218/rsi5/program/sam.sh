source setup.sh
export CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$ASPIRE_REPO/src:$ASPIRE_REPO/third_party/sam3 HF_HUB_OFFLINE=1
exec $ASPIRE_REPO/.venv-sam3/bin/python -c 'import torch,random,numpy as np; torch.manual_seed(0);random.seed(0);np.random.seed(0);from cap_harness.providers.sam3.service import main; main()' --port 12614
