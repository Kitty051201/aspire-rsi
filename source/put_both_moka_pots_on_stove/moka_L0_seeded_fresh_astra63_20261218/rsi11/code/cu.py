import os,sys,random,traceback,time,base64
import numpy as np,torch
from scipy.spatial.transform import Rotation
from cap_harness.providers.curobo import service as srv
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter,CameraObservation,JointState
from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
from curobo.types import Pose
def seed():
 random.seed(42);np.random.seed(42);torch.manual_seed(42)
seed()
def T(x):return torch.as_tensor(np.asarray(x),device='cuda',dtype=torch.float32)
names=['panda_joint'+str(i+1) for i in range(7)]
f=FilterDepth((320,320),.04,2.,.15,3,1.,.007)
seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.012,use_cuda_graph=False)
seg=RobotSegmenter(seg.kinematics,distance_threshold=.012,use_cuda_graph=False,ops_dtype=torch.float32)
mp=Mapper(MapperCfg(extent_meters_xyz=(1.28,1.28,1.28),grid_center=T([.45,0,.15]),voxel_size=.005,truncation_distance=.02,image_height=320,image_width=320))
def scan(d,k,x,q):
 a,v=f(T(d)[None]);b=a.clone();b[~v.bool()]=0
 pose=Pose(position=T(x[:3,3])[None],quaternion=T(Rotation.from_matrix(x[:3,:3]).as_quat()[[3,0,1,2]])[None])
 cam=CameraObservation(depth_image=b,intrinsics=T(k)[None],pose=pose,depth_to_meter=1.,rgb_image=torch.zeros((1,320,320,3),device='cuda',dtype=torch.uint8))
 seg.update_camera_projection(cam)
 mask,clean=seg.get_robot_mask(cam,JointState(position=T(q)[None],joint_names=names))
 cam.depth_image=clean
 mp.reset();mp.integrate(camera_observation=cam)
 pts=mp.extract_occupied_voxels(surface_only=True).centers.cpu().numpy()
 return clean.cpu().numpy()[0],pts,[int(v.sum()),int(mask.sum()),len(pts)]
def req(q,points=None,pos=None,quat=None):
 return srv.PlanRequest(base_frame='base',model='panda',joint_positions={'arm':list(q)},joint_names={'arm':names},base_transforms={'arm':np.eye(4).tolist()},end_effector_links={'arm':'panda_hand'},arm='arm',scene_points_base64=None if points is None else srv.encode_numpy(points.astype(np.float32)),voxel_size_m=.008,target=srv.Target(type='pose',position=pos,quaternion_wxyz=quat))
def plan(q,points,pos,quat):
 r=req(q,points,pos,quat)
 try:
  path=srv.decode_numpy(srv._plan(r).joint_positions_base64)
 except srv.HTTPException as e:
  if e.status_code==422:return None,str(e.detail)[:500]
  raise
 return path,None
if __name__=='__main__':
 d=np.full((320,320),.5);d[60:160,140:144]=.37;d[10,15]=0;d[40,60]=.2
 x=np.eye(4);x[:3,3]=[.4,0,.55];x[1,1]=x[2,2]=-1
 q=[0,-.5,0,-2.,0,1.5,.8]
 clean,pts,counts=scan(d,[[300,0,160],[0,300,160],[0,0,1]],x,q)
 print('probe',counts,clean[10,15],clean[40,60],(abs(clean[60:160,140:144]-.37)<.01).sum(),pts.mean(0))

def fk(q):
 a=seg.kinematics.compute_kinematics(JointState(position=T(np.atleast_2d(q)),joint_names=names)).tool_poses.to_dict()['panda_hand']
 return a.position.cpu().numpy().reshape(-1,3),a.quaternion.cpu().numpy().reshape(-1,4)

def reset():
 seed()
 p=srv._planner(req([0,-.5,0,-2,0,1.5,.8]))
 p.reset_seed()
