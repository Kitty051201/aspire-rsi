import torch,numpy as np
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter,CameraObservation,JointState
from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
from curobo.types import Pose
from cap_harness.providers.curobo import service as v
T=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
N=lambda x:x.detach().cpu().numpy()
f=FilterDepth((384,384),depth_maximum_distance=2.4,flying_pixel_threshold=.065,bilateral_kernel_size=None)
seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.025,use_cuda_graph=False)
mapper=Mapper(MapperCfg(extent_meters_xyz=(2.,2.,2.),voxel_size=.008,truncation_distance=.024,image_height=384,image_width=384))
def run(q,depth=None,K=None,pos=None,quat=None,world=None,target=None):
 if depth is not None:
  z,valid=f(T(depth)[None])
  cam=CameraObservation(rgb_image=torch.zeros((1,384,384,3),device="cuda",dtype=torch.uint8),depth_image=z,pose=Pose(position=T(pos)[None],quaternion=T(quat)[None]),intrinsics=T(K)[None],depth_to_meter=1.)
  seg.update_camera_projection(cam)
  mask,clean=seg.get_robot_mask_from_active_js(cam,JointState.from_position(T(q)[None]))
  cam.depth_image=clean.contiguous()
  mapper.reset();mapper.integrate(camera_observation=cam)
  pts=mapper.extract_occupied_voxels(surface_only=True).centers
  return dict(z=N(clean).reshape(depth.shape),valid=N(valid),robot=N(mask),pts=N(pts))
 req=v.PlanRequest(base_frame='panda_link0',model='panda',joint_positions={'primary':q.tolist()},joint_names={'primary':['panda_joint'+str(i) for i in range(1,8)]},base_transforms={'primary':np.eye(4).tolist()},end_effector_links={'primary':'panda_hand'},scene_points_base64=v.encode_numpy(world.astype('f')),voxel_size_m=.012,arm='primary',target=v.Target(type='pose',position=target[:3].tolist(),quaternion_wxyz=target[3:].tolist()),interpolation_dt_s=.05)
 try:
  res=v._plan(req)
  return dict(path=v.decode_numpy(res.joint_positions_base64))
 except v.HTTPException as ex:
  if ex.status_code!=422:raise
  return dict(fail=str(ex.detail))
