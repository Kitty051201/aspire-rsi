import os,sys,subprocess,multiprocessing as mp
from pathlib import Path
class Service:
 def __init__(self,name):
  repo=os.environ['ASPIRE_REPO'];sim=name=='curobo'
  exe=repo+'/.venv-'+('sam3' if name=='sam' else name)+'/bin/python' if name!='dino' else '/data20t/embodied/share/inter-nav/envs/CapNav/bin/python'
  self.c,ch=mp.Pipe()
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='4' if sim else '5',PYTHONPATH=repo+'/src:'+repo+'/third_party/curobo:'+repo+'/third_party/sam3',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1')
  self.p=subprocess.Popen([exe,'-u',str(Path(__file__).with_name('worker.py')),name,str(ch.fileno())],pass_fds=[ch.fileno()],env=env)
  ch.close()
 def __call__(self,*a):
  self.c.send(a)
  if not self.c.poll(600):raise TimeoutError('model')
  ok,r=self.c.recv()
  if not ok:raise RuntimeError(r)
  return r
 def close(self):
  self.c.close()
  try:self.p.wait(timeout=8)
  except subprocess.TimeoutExpired:self.p.terminate();self.p.wait()
if __name__=='__main__':
 import host as h,numpy as np
 cu,sa,di=[Service(k) for k in ('curobo','sam','dino')]
 try:
  row,e,o,init=h.begin(0)
  try:
   im,z,k,T=h.capture(row,e,o,0,0)
   s=e.native.env.sim
   T[:3,3]-=s.data.get_body_xpos('robot0_base')
   h.Image.fromarray(im).save('sample.png')
   q=o['robot0_joint_pos']
   print('eef',o['robot0_eef_pos']-s.data.get_body_xpos('robot0_base'),o['robot0_eef_quat'],q,cu('fk',q))
   d,pts,n=cu('depth',z,k,T,q)
   print('retained',np.count_nonzero(d),'mapped',len(pts),'self',n)
   np.savez("sample.npz",im=im,z=d,k=k,T=T,pts=pts)
   print('dino',di(im))
   print('sam',{p:[(round(sc,2),int(m.sum())) for sc,m in a[:4]] for p,a in sa(im,['mug','microwave oven','handle']).items()})
  finally:e.close()
 finally:
  for x in (cu,sa,di):x.close()


