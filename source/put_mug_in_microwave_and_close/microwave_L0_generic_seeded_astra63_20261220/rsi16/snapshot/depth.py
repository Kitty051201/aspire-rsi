import torch,numpy as np
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter,CameraObservation,JointState
from curobo._src.types.pose import Pose
from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
from cap_harness.providers.curobo import service as cu
torch.manual_seed(0)
N=320
f=FilterDepth((N,N),.06,2.,.45,3,1.,.007)
robot=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.016,use_cuda_graph=False)
mapper=Mapper(MapperCfg(extent_meters_xyz=(2.,2.,2.),voxel_size=.008,image_height=N,image_width=N))
def t(v):return torch.as_tensor(np.ascontiguousarray(v),device='cuda',dtype=torch.float32).unsqueeze(0)
def process(z,K,T,q):
 d,ok=f(t(z))
 cam=CameraObservation(depth_to_meter=1.,rgb_image=torch.zeros((1,N,N,3),device="cuda",dtype=torch.uint8),depth_image=d,intrinsics=t(K),pose=Pose.from_matrix(t(T)))
 robot.update_camera_projection(cam)
 mask,d2=robot.get_robot_mask(cam,JointState.from_position(t(q),joint_names=['panda_joint'+str(i+1) for i in range(7)]))
 cam.depth_image=d2.contiguous()
 mapper.reset()
 mapper.integrate(cam)
 pts=mapper.extract_occupied_voxels(surface_only=True).centers
 return d2[0].cpu().numpy(),pts.cpu().numpy(),int(mask.sum())
if __name__=='__main__':
 z=np.full((N,N),.75);z[64:128,80:83]=.5;z[163,32]=0;z[180,45]=3;z[171,171]=.22
 d,pts,n=process(z,[[300,0,160],[0,300,160],[0,0,1]],np.eye(4),[0,-.5,0,-2.,0,1.5,.75])
 print('probe',d[163,32],d[180,45],d[171,171],np.count_nonzero(d[64:128,80:83]),len(pts),n)


