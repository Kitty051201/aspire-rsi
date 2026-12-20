import os,sys,pickle,subprocess
import numpy as np
from scipy.spatial.transform import Rotation as Rot
class Worker:
 def __init__(self):
  r,w=os.pipe()
  base='/data20t/embodied/why/aspire/ASPIRE'
  env=dict(os.environ,PYTHONPATH=base+'/src:'+base+'/third_party/curobo',CUDA_VISIBLE_DEVICES='6',PYTHONHASHSEED='0')
  self.p=subprocess.Popen([base+'/.venv-curobo/bin/python','-u','worker.py',str(w)],env=env,pass_fds=(w,),stdin=subprocess.PIPE)
  self.f=os.fdopen(r,'rb');os.close(w)
 def req(self,mode,args):
  pickle.dump((mode,args),self.p.stdin);self.p.stdin.flush()
  ok,r=pickle.load(self.f)
  if not ok:raise RuntimeError(r)
  return r
 def close(self):
  self.p.stdin.close();self.p.wait()
 def cloud(self,d):
  z,pts=self.req('observe',d)
  v,u=np.indices(z.shape)
  xyz=(np.stack((u+.5,v+.5,np.ones_like(z)),axis=-1)@np.linalg.inv(d['K']).T*z[...,None])@Rot.from_quat(np.roll(d['q'],-1)).as_matrix().T+d['p']
  return xyz,z>0,pts
if __name__=='__main__':
 obs,boxes,masks=pickle.load(open('rgbd.bin','rb'))
 w=Worker()
 try:
  xyz,valid,pts=w.cloud(obs['agentview'])
  mug=xyz[valid&masks['mug']]
  p=np.median(mug,axis=0)
  p[2]=np.max(mug[:,2])+.18
  route=w.req('plan',(obs['j'],pts[pts[:,2]>-.025],p,np.array([0.,1,0,0]),None))
  print('route',None if route is None else route.shape)
 finally:w.close()
