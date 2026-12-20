from mapping import *
import pickle,sys,traceback
from cap_harness.providers.curobo import service as S
names=['panda_joint'+str(i) for i in range(1,8)]
import os,tempfile
from pathlib import Path
import curobo
file=tempfile.NamedTemporaryFile(suffix='.yml',mode='w')
file.write((Path(curobo.__file__).parent/'content/configs/robot/franka.yml').read_text().replace('panda_finger_joint1: 0.04','panda_finger_joint1: 0.005').replace('panda_finger_joint2: 0.04','panda_finger_joint2: 0.005'));file.flush()
def plan(j,pts,pos,quat,held,closed=False):
 os.environ['CAP_HARNESS_CUROBO_PANDA_CONFIG']=file.name if closed else 'franka.yml'
 req=S.PlanRequest(base_frame='robot_base',model='panda',joint_positions={'arm':j.tolist()},joint_names={'arm':names},base_transforms={'arm':np.eye(4).tolist()},end_effector_links={'arm':'panda_hand'},scene_points_base64=S.encode_numpy(pts.astype('float32')),voxel_size_m=.008,arm='arm',target=dict(type='pose',position=pos.tolist(),quaternion_wxyz=quat.tolist(),frame='robot_base'))
 planner=S._planner(req)
 current=S._state(req,planner)
 fk=planner.compute_kinematics(current).tool_poses.get_link_pose('panda_hand')
 print('FK',fk.position,fk.quaternion)
 if held is not None:
  planner.attachment_manager.update(T(held),current)
 elif getattr(planner,'_attachment_manager',None) is not None:
  planner.attachment_manager.detach()
 if len(pos)==7:
  req.target=S.Target(type='joints',joint_positions=pos.tolist())
  result=planner.plan_cspace(S._joint_goal(req,planner),current)
 else:result=planner.plan_pose(S._goal(req,{'arm':req.target},planner,current),current)
 try:
  path,dt,n=S._trajectory(result,planner=planner,current=current)
 except S.HTTPException as ex:
  print('infeasible',str(ex.detail)[:400]);return None
 return path[:,S._requested_indices(req,'arm',n)]
if __name__=='__main__':
 out=open(int(sys.argv[1]),'wb')
 m=Mapping()
 while True:
  try:mode,args=pickle.load(sys.stdin.buffer)
  except EOFError:break
  try:result=(True,m.observe(**args) if mode=='observe' else plan(*args))
  except Exception as ex:
   traceback.print_exc();result=(False,str(getattr(ex,'detail',ex)))
  pickle.dump(result,out);out.flush()
