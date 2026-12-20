import numpy as np,torch
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter
from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
from curobo._src.types.camera import CameraObservation
from curobo.types import JointState, Pose
torch.manual_seed(0)
T=lambda x:torch.as_tensor(np.array(x),device='cuda',dtype=torch.float32)[None].contiguous()
F=FilterDepth((320,320),.04,2.,.08,None)
S=RobotSegmenter.from_robot_file("franka.yml",distance_threshold=.045,use_cuda_graph=False)
S._ops_dtype=torch.float32
M=Mapper(MapperCfg(extent_meters_xyz=(1.4,1.4,1.2),grid_center=torch.tensor([.45,0,.25],device='cuda'),voxel_size=.006,truncation_distance=.024,image_height=320,image_width=320,depth_minimum_distance=.04,depth_maximum_distance=2.))
def run(d,K,p,r,q,rgb,near=False):
 S.distance_threshold=.013 if near else .045
 dep,valid=F(T(d))
 cam=CameraObservation(rgb_image=T(rgb).byte(),depth_image=dep,pose=Pose(position=T(p),quaternion=T(r)),intrinsics=T(K),depth_to_meter=1.)
 j=JointState.from_position(T(q),joint_names=S.kinematics.joint_names)
 S.update_camera_projection(cam)
 mask,clean=S.get_robot_mask(cam,j)
 cam.depth_image=clean.contiguous()
 pts=cam.get_pointcloud(project_to_pose=True).reshape(320,320,3)
 pts[clean[0]<=0]=torch.nan
 M.reset()
 M.integrate(camera_observation=cam)
 vox=M.extract_occupied_voxels(surface_only=True).centers
 fk=S.kinematics.compute_kinematics(j)
 print('valid',valid.sum().item(),'robot',mask.sum().item(),'mapped',vox.shape,'fk',fk.tool_poses)
 return dict(xyz=pts.cpu().numpy(),vox=vox.cpu().numpy())
if __name__=='__main__':
 d=np.ones((320,320));d[100,100]=0;d[60,60]=1.5;d[:,150:155]=.7
 y,v=F(T(d));print('compat',y[0,100,100],y[0,60,60],y[0,110,149:156])
 np.savez('map.npz',**run(**np.load('a.npz')))
