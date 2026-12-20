import numpy as np,torch
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter,CameraObservation,JointState
from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
from curobo._src.types.pose import Pose
T=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float32)
N=320
seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.022,use_cuda_graph=False)
filt=FilterDepth((N,N),depth_minimum_distance=.025,depth_maximum_distance=2.,flying_pixel_threshold=.04,bilateral_kernel_size=3,bilateral_sigma_depth=.004)
mapper=Mapper(MapperCfg(extent_meters_xyz=(1.6,1.6,1.2),voxel_size=.006,grid_center=T([.4,0,.25]),image_height=N,image_width=N))
def run(views,q,*args):
 if args:
  from motion import motion
  return motion(views,q,*args)
 mapper.reset();out=[]
 for rgb,d,K,X in views:
  a,valid=filt(T(d[None]))
  obs=CameraObservation(depth_image=a.clone(),intrinsics=T(K[None]),pose=Pose.from_matrix(T(X[None])),depth_to_meter=1.,rgb_image=torch.as_tensor(rgb[None],device='cuda'))
  seg.update_camera_projection(obs)
  mask,depth=seg.get_robot_mask_from_active_js(obs,JointState.from_position(T(q[None])))
  obs.depth_image=depth
  mapper.integrate(camera_observation=obs)
  out.append((depth.cpu().numpy()[0],int(mask.sum()),int(valid.sum())))
 return out,mapper.extract_occupied_voxels(surface_only=True).centers.cpu().numpy()
