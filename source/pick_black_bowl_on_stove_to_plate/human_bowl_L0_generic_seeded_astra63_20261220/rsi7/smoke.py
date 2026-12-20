from host import *
from client import Client
from scipy.spatial.transform import Rotation as Rot
from robosuite.utils.camera_utils import get_real_depth_map,get_camera_extrinsic_matrix,get_camera_intrinsic_matrix
def state(e,o):
 sim=e.native.env.sim
 base=sim.data.get_body_xpos('robot0_base').copy()
 return o['robot0_joint_pos'],o['robot0_eef_pos']-base,Rot.from_quat(o['robot0_eef_quat']).as_matrix(),o['robot0_gripper_qpos'],base
def cam(e,o,k=0):
 s=e.native.env.sim;n=['agentview','robot0_eye_in_hand'][k]
 K=get_camera_intrinsic_matrix(s,n,320,320)
 T=get_camera_extrinsic_matrix(s,n);T[:3,3]-=s.data.get_body_xpos('robot0_base')
 return get_real_depth_map(s,o[n+'_depth'][::-1].squeeze()),K,np.r_[T[:3,3],np.roll(Rot.from_matrix(T[:3,:3]).as_quat(),1)]
if __name__=='__main__':
 row=json.load(open('cases.json'))[0]
 e,o,*_=initialize(row)
 try:
  x=rgb(row,o,0)
  q,p,R,g,base=state(e,o)
  print('self',q,p,R,g,base)
  for mode in ['cu','dino','sam']:
   c=Client(mode)
   try:
    if mode=='cu':
     z=c(('depth',*cam(e,o),q))
     a,b,_=c(('fk',q[None]))
     print('self fk',a,b)
    else:
     for l,s,v in c(x):print(mode,l,round(s,3),v if mode=='dino' else np.argwhere(v).mean(0))
   except Exception as ex:print(ex)
   finally:c.close()
 finally:e.close()
