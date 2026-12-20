import numpy as np,random,torch
from scipy.spatial.transform import Rotation as Rot
from curobo._src.perception.robot_segmenter import RobotSegmenter,CameraObservation,JointState
from curobo._src.perception.filter_depth import FilterDepth
from curobo.types import Pose
from cap_harness.providers.curobo import service as srv
def seed():random.seed(17);np.random.seed(17);torch.manual_seed(17)
seed()
segment=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.017,use_cuda_graph=False)
kin=segment._kinematics
def gpu(x):return torch.tensor(x,device='cuda',dtype=torch.float32)
names=['panda_joint'+str(k) for k in range(1,8)]
def js(q):return JointState.from_position(gpu(np.asarray(q).reshape(-1,7)),joint_names=names)
def quat(r):return np.roll(Rot.from_matrix(r).as_quat(),1)
def depth(x,j='0'):
 d=x['depth'+j];T=x['T'+j];f=float(x['F'+j]);c=(len(d)-1)/2
 flt=FilterDepth(d.shape,depth_minimum_distance=.035,depth_maximum_distance=2.4,flying_pixel_threshold=.28,bilateral_kernel_size=None)
 dd,valid=flt(gpu(d)[None])
 cam=CameraObservation(depth_image=dd,intrinsics=gpu([[[f,0,c],[0,f,c],[0,0,1]]]),pose=Pose(position=gpu(T[:3,3])[None],quaternion=gpu(quat(T[:3,:3]))[None]),depth_to_meter=1.)
 segment.update_camera_projection(cam)
 mask,dep=segment.get_robot_mask(cam,js(x['q']))
 y,u=np.indices(d.shape)
 p=(np.stack([(u-c)/f,(y-c)/f,np.ones_like(d)],-1)*dep.cpu().numpy().reshape(d.shape+(1,)))@T[:3,:3].T+T[:3,3]
 p[dep.cpu().numpy().reshape(d.shape)<=0]=np.nan
 return p,mask.cpu().numpy().reshape(d.shape)
if __name__=='__main__':
 x=dict(np.load('compat.npz'))
 print(kin.compute_kinematics(js(x['q'])).tool_poses.to_dict(),x['tcp'])
 p,m=depth(x);print(m.sum(),np.isfinite(p[:,:,2]).sum())
 np.save('points.npy',p)
 y=x.copy();y['depth0']=np.ones_like(x['depth0']);d=y['depth0'];d[5,5]=0;d[10,10]=.5;d[18:22,10:90]=.6
 p,m=depth(y); print(p[5,5],p[10,10],np.isfinite(p[18:22,10:90,0]).sum())
def fk(q):
 state=kin.compute_kinematics(js(q))
 tool=state.tool_poses.to_dict()['panda_hand']
 pos=tool.position.cpu().numpy().reshape(-1,3)
 R=Rot.from_quat(np.roll(tool.quaternion.cpu().numpy().reshape(-1,4),-1,axis=1)).as_matrix()
 return pos,R,state.robot_spheres.cpu().numpy().reshape(len(pos),-1,4)
def plan(q,p,R,cloud):
 seed()
 req=srv.PlanRequest(base_frame='panda_link0',model='panda',joint_positions={'arm':q.tolist()},joint_names={'arm':names},base_transforms={'arm':np.eye(4).tolist()},end_effector_links={'arm':'panda_hand'},scene_points_base64=srv.encode_numpy(cloud.astype('f')),voxel_size_m=.009,interpolation_dt_s=.025,arm='arm',target=srv.Target(type='pose',position=p.tolist(),quaternion_wxyz=quat(R).tolist()))
 try:
  result=srv._plan(req)
  path=srv.decode_numpy(result.joint_positions_base64)
  return path,fk(path),None
 except srv.HTTPException as ex:
  if ex.status_code!=422:raise
  return None,None,str(ex.detail)[:600]
