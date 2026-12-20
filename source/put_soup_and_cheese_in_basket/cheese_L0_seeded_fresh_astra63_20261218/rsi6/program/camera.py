from protocol import *
from robosuite.utils.camera_utils import get_camera_intrinsic_matrix as intrinsic,get_camera_extrinsic_matrix as extrinsic,get_real_depth_map
def observe(e,c,o,t):
 sim=e.native.env.sim
 base=sim.data.get_body_xpos('robot0_link0').copy()
 data={'q':o['robot0_joint_pos'],'tcp':o['robot0_eef_pos']-base,'quat':o['robot0_eef_quat'],'fingers':o['robot0_gripper_qpos']}
 for k,cam in enumerate(['agentview','robot0_eye_in_hand']):
  T=extrinsic(sim,cam);T[:3,3]-=base
  data['T'+str(k)]=T;data['K'+str(k)]=intrinsic(sim,cam,384,384)
  data['depth'+str(k)]=get_real_depth_map(sim,o[cam+'_depth'][::-1].squeeze())
  data['rgb'+str(k)]=noisy(c,o,cam,t)
 return data
