import torch,numpy as np
from cap_harness.providers.curobo import service as S
from curobo.types import JointState
from scipy.spatial.transform import Rotation as Rot
names=['panda_joint'+str(i+1) for i in range(7)]
def fk(planner,q):
 state=JointState.from_position(torch.tensor(q,dtype=torch.float32,device='cuda'),joint_names=names)
 pose=planner.compute_kinematics(state).tool_poses.to_dict()['panda_hand']
 return pose.position.cpu().numpy().reshape(-1,3),pose.quaternion.cpu().numpy().reshape(-1,4)[:,[1,2,3,0]]
def motion(q,P,Q,target,quat,cloud):
 req=S.PlanRequest(base_frame='panda_link0',model='panda',joint_positions={'main':q.tolist()},joint_names={'main':names},base_transforms={'main':np.eye(4).tolist()},end_effector_links={'main':'panda_hand'},arm='main',scene_points_base64=S.encode_numpy(cloud.astype(np.float32)),voxel_size_m=.009,target=S.Target(type='pose',position=target.tolist(),quaternion_wxyz=quat[[3,0,1,2]].tolist()))
 planner=S._planner(req)
 x,r=fk(planner,q[None]);A=Rot.from_quat(r[0]);B=Rot.from_quat(Q);C=Rot.from_quat(quat)
 shift=A.inv().apply(P-x[0]);offset=A.inv()*B
 rot=C*offset.inv()
 req.target.position=(target-rot.apply(shift)).tolist()
 req.target.quaternion_wxyz=rot.as_quat()[[3,0,1,2]].tolist()
 try:
  result=S._plan(req)
 except S.HTTPException as ex:
  if ex.status_code==422:return None,str(ex.detail)[:400]
  raise
 path=S.decode_numpy(result.joint_positions_base64)
 p,u=fk(planner,path)
 rr=Rot.from_quat(u)
 return np.c_[p+rr.apply(shift),(rr*offset).as_quat()],(shift,offset.as_quat(),len(path))
