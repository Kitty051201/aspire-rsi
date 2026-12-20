import random,numpy as np,torch
from rpc import api
from cap_harness.providers.curobo import service as s
from curobo.types import JointState
torch.manual_seed(0);random.seed(0);np.random.seed(0)
def req(q,pos,quat):
 return s.PlanRequest(arm='primary',model='panda',base_frame='base',joint_positions={'primary':list(q)},joint_names={'primary':['panda_joint'+str(i+1) for i in range(7)]},base_transforms={'primary':np.eye(4).tolist()},end_effector_links={'primary':'panda_hand'},target=s.Target(type='pose',position=list(pos),quaternion_wxyz=list(quat)),voxel_size_m=.008)
planner=s._planner(req(np.zeros(7),[0,0,0],[1,0,0,0]))
def fk(q):
 js=JointState.from_position(torch.tensor(np.ascontiguousarray(np.atleast_2d(q)),device='cuda',dtype=torch.float32),joint_names=planner.joint_names)
 kin=planner.compute_kinematics(js)
 pose=kin.tool_poses.to_dict()['panda_hand']
 return pose.position.cpu().numpy().reshape(-1,3),pose.quaternion.cpu().numpy().reshape(-1,4)
def plan(q,pos=None,quat=None,points=None):
 if pos is None:return fk(q)
 r=req(q,pos,quat)
 r.scene_points_base64=s.encode_numpy(points)
 try:
  scene=s._scene(r,None)
  s._purge_scene_mesh_cache(planner);planner.update_world(scene)
  planner.reset_seed()
  current=s._state(r,planner)
  result=planner.plan_pose(s._goal(r,{'primary':r.target},planner,current),current)
  path,dt,names=s._trajectory(result,planner=planner,current=current)
  path=path[:,[names.index(n) for n in planner.joint_names]]
  return path,fk(path)
 except s.HTTPException as e:
  if e.status_code==422:return str(e.detail)[:350]
  raise
api(12418,plan)
