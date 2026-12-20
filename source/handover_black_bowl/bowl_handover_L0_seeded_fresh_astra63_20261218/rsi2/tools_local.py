import subprocess,sys,os,numpy as np
from multiprocessing import Pipe
from pathlib import Path
root=Path(os.environ['ASPIRE_REPO'])
class Services:
 def __init__(self):
  self.active={}
  for name,py in [('cu',root/'.venv-curobo/bin/python'),('sam',root/'.venv-sam3/bin/python'),('dino','/data20t/embodied/share/inter-nav/envs/CapNav/bin/python')]:
   a,b=Pipe()
   env=dict(os.environ,PYTHONPATH=str(root/'src') if name!='dino' else '',CUDA_VISIBLE_DEVICES='0' if name=='cu' else '1',HF_HUB_OFFLINE='1',CAP_HARNESS_CUROBO_DISABLE_COLLISION='0')
   p=subprocess.Popen([py,'-u',Path(__file__).with_name('worker.py'),name,str(b.fileno())],pass_fds=[b.fileno()],env=env)
   b.close();self.active[name]=a,p
 def __call__(self,name,fn,*args):
  a,p=self.active[name];a.send((fn,args))
  if not a.poll(210):raise TimeoutError(name)
  ok,r=a.recv()
  if not ok:raise RuntimeError(r)
  return r
 def close(self):
  for a,p in self.active.values():a.close()
  for a,p in self.active.values():
   try:p.wait(10)
   except subprocess.TimeoutExpired:p.terminate();p.wait()
