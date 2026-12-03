"""Private experiment launcher; leaves shared provider installations unchanged."""
import importlib
import importlib.util
import os
import random
import sys

import numpy as np

module=sys.argv[1]
sys.argv=[module]+sys.argv[2:]
random.seed(0)
np.random.seed(0)
if module.endswith('graspnet.service'):
    os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH','true')
    if importlib.util.find_spec('torch') is not None:
        import torch
        torch.manual_seed(0)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(0)
# Import under its canonical module name: FastAPI/Pydantic resolves postponed
# response annotations via sys.modules, which runpy without alter_sys breaks.
service=importlib.import_module(module)
if '--check-schema' in sys.argv:
    service.app.openapi()
    print('Canonical-module OpenAPI schema valid')
else:
    service.main()
