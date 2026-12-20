import torch, numpy as np
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter,JointState,CameraObservation
from curobo._src.types.pose import Pose
from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
torch.manual_seed(42)
f=FilterDepth((320,320),.025,3.,.18,None)
r=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.015,use_cuda_graph=False)
r=RobotSegmenter(r.kinematics,.015,False,ops_dtype=torch.float32)
m=Mapper(MapperCfg(image_height=320,image_width=320,extent_meters_xyz=(1.6,1.6,1.2),grid_center=(.4,0,.25),voxel_size=.008,truncation_distance=.03))
def tensor(x):return torch.tensor(x,device='cuda',dtype=torch.float32).unsqueeze(0)
def process(depth,K,p,w,q):
 z,valid=f(tensor(depth))
 o=CameraObservation(depth_to_meter=1.,rgb_image=torch.zeros((1,320,320,3),dtype=torch.uint8,device="cuda"),depth_image=z.contiguous(),intrinsics=tensor(K),pose=Pose(position=tensor(p),quaternion=tensor(w)))
 js=JointState(position=tensor(q),joint_names=['panda_joint'+str(i) for i in range(1,8)])
 r.update_camera_projection(o)
 mask,clean=r.get_robot_mask(o,js)
 o.depth_image=clean.contiguous()
 m.reset()
 m.integrate(camera_observation=o)
 xyz=m.extract_occupied_voxels(surface_only=True).centers
 return clean[0].cpu().numpy(),xyz.cpu().numpy(),int(mask.sum())
if __name__=='__main__':
 d=np.ones((320,320));d[90:120,60:64]=.5;d[3,3]=.4;d[7,7]=9
 y,_=f(tensor(d));print(y[0,3,3],y[0,7,7],(y[0,90:120,60:64]>0).sum())
 z,x,n=process(d,[[250,0,160],[0,250,160],[0,0,1]],[.4,0,1.1],[0,1,0,0],[0,-.3,0,-2,0,1.5,.8])
 print(z.shape,x.shape,n)
