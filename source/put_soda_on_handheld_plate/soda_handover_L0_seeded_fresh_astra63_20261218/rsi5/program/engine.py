import os,sys,random,io,base64,traceback,json
import numpy as np
output=sys.stdout
sys.stdout=sys.stderr
random.seed(0);np.random.seed(0)
import depth as dep
from cap_harness.providers.curobo import service as svc
from cap_harness.providers.wire import encode_numpy,decode_numpy
from fastapi import HTTPException
assert not svc._collision_disabled('panda')
# Already filtered with the calibrated robot. Preserve all other points.
svc._carve_robot_points=lambda request,robot,points:points
def local_ik(q,target,rot):
 from scipy.spatial.transform import Rotation
 from scipy.optimize import least_squares
 desired=Rotation.from_quat(np.roll(rot,-1))
 def residual(x):
  js=dep.JointState.from_position(dep.T(x),joint_names=dep.S.kinematics.joint_names)
  fk=dep.S.kinematics.compute_kinematics(js).tool_poses
  t=fk.position.cpu().numpy().ravel()
  r=Rotation.from_quat(np.roll(fk.quaternion.cpu().numpy().ravel(),-1))
  return np.r_[t-target,.25*(desired.inv()*r).as_rotvec(),.005*(x-q)]
 def jac(x):
  h=.0003
  return np.stack([(residual(x+d)-residual(x-d))/(2*h) for d in h*np.eye(7)],axis=1)
 ans=least_squares(residual,q,jac=jac,max_nfev=16)
 return ans.x if np.linalg.norm(ans.fun[:6])<.001 else None
def plan(q,points,target,rot,local=False):
 req=svc.PlanRequest(base_frame='robot_base',model='panda',arm='primary',joint_positions={'primary':q.tolist()},joint_names={'primary':[f'panda_joint{i+1}' for i in range(7)]},base_transforms={'primary':np.eye(4).tolist()},end_effector_links={'primary':'panda_hand'},scene_points_base64=encode_numpy(points),voxel_size_m=.008,interpolation_dt_s=.025,target=dict(type='pose',position=target.tolist(),quaternion_wxyz=rot.tolist()))
 if local:
  x=local_ik(q,target,rot)
  if x is None:return dict(rejected='no local IK')
  req.target=svc.Target(type='joints',joint_positions=x.tolist())
 try:
  res=svc._plan(req)
 except HTTPException as err:
  if err.status_code!=422:raise
  return dict(rejected=str(err.detail)[:500])
 path=decode_numpy(res.joint_positions_base64)
 js=dep.JointState.from_position(dep.T(path)[0],joint_names=dep.S.kinematics.joint_names)
 fk=dep.S.kinematics.compute_kinematics(js).tool_poses
 return dict(path=path,positions=fk.position.cpu().numpy().reshape(-1,3),rotations=fk.quaternion.cpu().numpy().reshape(-1,4))
for line in sys.stdin:
 try:
  data=dict(np.load(io.BytesIO(base64.b64decode(line))))
  out=dep.run(**data) if 'd' in data else plan(**data)
 except Exception as exc:
  traceback.print_exc()
  out=dict(error=repr(exc))
 buf=io.BytesIO();np.savez(buf,**out)
 print('RESULT'+base64.b64encode(buf.getvalue()).decode(),file=output,flush=True)
