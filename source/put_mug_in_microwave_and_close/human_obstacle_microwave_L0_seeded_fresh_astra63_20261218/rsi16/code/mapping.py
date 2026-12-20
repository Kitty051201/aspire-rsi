import torch,numpy as np,random
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter
from curobo._src.perception.mapper.mapper import Mapper
from curobo._src.perception.mapper.mapper_cfg import MapperCfg
from curobo._src.types.camera import CameraObservation
from curobo._src.types.pose import Pose
from curobo._src.state.state_joint import JointState
def T(x):return torch.as_tensor(x,dtype=torch.float32,device="cuda").contiguous()
class Mapping:
 def __init__(self):
  random.seed(0);np.random.seed(0);torch.manual_seed(0)
  self.filter=FilterDepth((320,320),depth_minimum_distance=.035,depth_maximum_distance=2.2,flying_pixel_threshold=.05,bilateral_kernel_size=None)
  self.seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.012,use_cuda_graph=False)
  self.map=Mapper(MapperCfg(extent_meters_xyz=(1.6,1.6,1.6),grid_center=T([.4,0,.3]),voxel_size=.006,image_height=320,image_width=320,depth_minimum_distance=.035,depth_maximum_distance=2.2))
 def observe(self,z,K,p,q,j,rgb):
  depth,valid=self.filter(T(z)[None])
  camera=CameraObservation(depth_image=depth,pose=Pose(position=T([p]),quaternion=T([q])),intrinsics=T(K)[None],resolution=[320,320],depth_to_meter=1.,rgb_image=T(rgb)[None].byte())
  state=JointState.from_position(T([j]),joint_names=['panda_joint'+str(k) for k in range(1,8)])
  mask,clean=self.seg.get_robot_mask(camera,state)
  camera.depth_image=clean
  self.map.reset();self.map.integrate(camera_observation=camera)
  pts=self.map.extract_occupied_voxels(surface_only=True).centers.cpu().numpy()
  print('filter/robot/map',int((~valid).sum()),mask.sum().item(),len(pts))
  return clean[0].cpu().numpy(),pts
if __name__=='__main__':
 z=np.full((320,320),.7);z[80:150,170:175]=.55;z[200,200]=.38;z[10,10]=0
 a=Mapping()
 clean,pts=a.observe(z,[[300,0,160],[0,300,160],[0,0,1]],[.4,0,1],[0,1,0,0],[0,-.8,0,-2.2,0,1.6,.8],np.zeros((320,320,3)))
 print(clean[10,10],clean[200,200],np.sum(clean[80:150,170:175]>.1),len(pts))
