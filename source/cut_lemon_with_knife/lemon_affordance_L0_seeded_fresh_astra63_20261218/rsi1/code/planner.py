from cap_harness.providers.curobo import service
import random,torch,numpy as np
def seed():
 random.seed(42);np.random.seed(42);torch.manual_seed(42)
seed()
original=service._planner
def seeded(req):
 seed()
 planner=original(req)
 planner.reset_seed()
 return planner
service._planner=seeded
service.main()

