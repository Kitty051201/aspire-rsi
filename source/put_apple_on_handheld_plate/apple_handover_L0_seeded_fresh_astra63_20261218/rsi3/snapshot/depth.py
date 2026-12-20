from rpc import api
import torch,numpy as np,random
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter
from curobo._src.perception.mapper.mapper import Mapper
from curobo._src.perception.mapper.mapper_cfg import MapperCfg
from curobo._src.types.camera import CameraObservation
from curobo.types import Pose,JointState
torch.manual_seed(0);np.random.seed(0);random.seed(0)
def T(x):return torch.tensor(x,device='cuda',dtype=torch.float32)
seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.018,use_cuda_graph=False)
seg._ops_dtype=torch.float32
f=FilterDepth((384,384),depth_minimum_distance=.04,depth_maximum_distance=2.6,flying_pixel_threshold=.35,bilateral_kernel_size=3,bilateral_sigma_spatial=1,bilateral_sigma_depth=.006)
mapper=Mapper(MapperCfg(extent_meters_xyz=(1.6,1.6,1.2),grid_center=(.5,0,.2),voxel_size=.005,truncation_distance=.02,image_height=384,image_width=384,depth_minimum_distance=.04,depth_maximum_distance=2.6))
def process(q,depth,K,p,w,rgb):
 dep,valid=f(T(depth)[None])
 camera=CameraObservation(depth_image=dep,depth_to_meter=1.,intrinsics=T(K)[None],pose=Pose(position=T(p)[None],quaternion=T(w)[None]),rgb_image=torch.tensor(rgb[None],device='cuda'))
 js=JointState.from_position(T(q)[None],joint_names=seg.kinematics.joint_names)
 seg.update_camera_projection(camera)
 mask,filtered=seg.get_robot_mask(camera,js)
 camera.depth_image=filtered
 mapper.reset();mapper.integrate(camera_observation=camera)
 points=mapper.extract_occupied_voxels(surface_only=True).centers.cpu().numpy()
 return filtered[0].cpu().numpy(),points,dict(removed=int(mask.sum()),invalid=int((~valid.bool()).sum()),voxels=len(points))
test=T(np.ones((1,384,384)));test[:,60:190,125:128]=.65;test[:,20,20]=0;test[:,40,40]=.76
z,_=f(test)
print('compat',z[0,20,20],z[0,40,40],(z[0,60:190,125:128]>.6).sum(),flush=True)
api(12416,process)
