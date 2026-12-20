import numpy as np, torch
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter
from curobo._src.types.camera import CameraObservation
from curobo.types import Pose,JointState
from cap_harness.providers.curobo import service as api
torch.manual_seed(31);np.random.seed(31)
def gpu(x):return torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32)
f=FilterDepth((384,384),.025,2.6,.32,3,1.2,.006)
seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.018,use_cuda_graph=False)
seg=RobotSegmenter(seg.kinematics,.018,False,torch.float32)
joints=['panda_joint'+str(i+1) for i in range(7)]
def filter_cloud(z,K,T,q):
 d,valid=f(gpu(z[None]))
 obs=CameraObservation(depth_image=d,intrinsics=gpu(K[None]),pose=Pose.from_matrix(gpu(T[None])),depth_to_meter=1.,resolution=[384,384])
 seg.update_camera_projection(obs)
 mask,filtered=seg.get_robot_mask(obs,JointState.from_position(gpu(q[None]),joint_names=joints))
 depth=filtered.reshape(384,384).cpu().numpy()
 y,x=np.indices(depth.shape)
 points=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T*depth[...,None]
 points=points@T[:3,:3].T+T[:3,3]
 points[depth<=0]=np.nan
 return points,dict(invalid=int((~valid).sum()),robot=int(mask.sum()),kept=int((depth>0).sum()))
