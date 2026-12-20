import os,sys,socket,subprocess
from multiprocessing.connection import Connection
from pathlib import Path
class Client:
 def __init__(self,mode):
  a,b=socket.socketpair();self.conn=Connection(a.detach())
  root=os.environ['ASPIRE_REPO']
  interp={'cu':root+'/.venv-curobo/bin/python','sam':root+'/.venv-sam3/bin/python','dino':'/data20t/embodied/share/inter-nav/envs/CapNav/bin/python'}[mode]
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='2' if mode=='cu' else '7',PYTHONPATH=root+'/src:'+root+'/third_party/'+{'cu':'curobo','sam':'sam3','dino':''}[mode],HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2')
  if mode=='dino':env.pop('PYTHONPATH')
  self.p=subprocess.Popen([interp,str(Path(__file__).with_name('worker.py')),mode,str(b.fileno())],pass_fds=[b.fileno()],env=env)
  b.close()
 def __call__(self,x):
  self.conn.send(x)
  y=self.conn.recv()
  if isinstance(y,Exception):raise y
  return y
 def close(self):
  self.conn.close()
  try:self.p.wait(timeout=30)
  except subprocess.TimeoutExpired:self.p.terminate();self.p.wait()

