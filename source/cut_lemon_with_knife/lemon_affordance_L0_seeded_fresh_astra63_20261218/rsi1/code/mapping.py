import numpy as np, torch, random
from curobo.perception import FilterDepth,Mapper,MapperCfg
from curobo._src.perception.robot_segmenter import RobotSegmenter
from curobo.types import JointState,Pose,CameraObservation
torch.manual_seed(42);random.seed(42);np.random.seed(42)
def gpu(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
def run(a):
 h,w=a['depth0'].shape
 f=FilterDepth(image_shape=(h,w),depth_minimum_distance=.04,depth_maximum_distance=2.,flying_pixel_threshold=.25,bilateral_kernel_size=None)
 r=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.016,use_cuda_graph=False)
 r=RobotSegmenter(r.kinematics,distance_threshold=.016,use_cuda_graph=False,ops_dtype=torch.float32)
 m=Mapper(MapperCfg(voxel_size=.006,esdf_voxel_size=.024,extent_meters_xyz=(1.8,1.8,1.5),extent_esdf_meters_xyz=(1.8,1.8,1.5),grid_center=torch.tensor([.4,0.,.3]),truncation_distance=.024,depth_minimum_distance=.04,depth_maximum_distance=2.,minimum_tsdf_weight=.01,num_cameras=1,image_height=h,image_width=w,device='cuda',block_size=2))
 js=JointState.from_position(gpu(a['q'])[None],joint_names=['panda_joint'+str(i) for i in range(1,8)])
 out={}
 for j in '01':
  dep=gpu(a['depth'+j])[None]
  z,_=f(torch.nan_to_num(dep))
  c=CameraObservation(name='camera',depth_image=z,rgb_image=torch.as_tensor(a['rgb'+j],device='cuda')[None],pose=Pose(position=gpu(a['pos'+j])[None],quaternion=gpu(a['quat'+j])[None]),intrinsics=gpu(a['K'+j])[None],depth_to_meter=1.,timestamp=gpu([0.]))
  r.update_camera_projection(c)
  mask,clean=r.get_robot_mask(c,js)
  print(j,dep.shape,z.shape,clean.shape,int((dep!=z).sum()),int(mask.sum()))
  c.depth_image=clean
  m.integrate(c)
  out['clean'+j]=clean[0].cpu().numpy().copy()
 out['map']=m.extract_occupied_voxels(surface_only=True).centers.cpu().numpy().copy()
 print(out['map'].shape)
 return out
if __name__=='__main__':import sys;np.savez_compressed(sys.argv[2],**run(np.load(sys.argv[1])))

