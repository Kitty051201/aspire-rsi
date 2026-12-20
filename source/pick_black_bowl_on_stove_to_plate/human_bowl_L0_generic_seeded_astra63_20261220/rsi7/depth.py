import torch,numpy as np
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter,CameraObservation,JointState
from curobo._src.types.pose import Pose
from cap_harness.providers.curobo.service import _voxelized_scene_mesh
from curobo.scene import Scene
def tensor(x):return torch.as_tensor(np.array(x),dtype=torch.float32,device='cuda')
class Depth:
 def __init__(self):
  self.f=FilterDepth((320,320),.03,3.,.25,None)
  self.seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.012,use_cuda_graph=False)
 def process(self,d,k,pose,q):
  z,v=self.f(tensor(d)[None])
  raw=tensor(d)[None]
  # Restore only coherent foreground ridges; reject single flying pixels.
  agree=lambda a:(torch.roll(raw,a,1)-raw).abs()<.004
  same=lambda a:(torch.roll(raw,a,2)-raw).abs()<.004
  keep=((agree(1)&agree(-1))|(same(1)&same(-1)))&(raw>.03)&(raw<3.)
  keep[:,[0,-1],:]=False;keep[:,:,[0,-1]]=False
  z=torch.where(keep,raw,z)
  obs=CameraObservation(depth_image=z,intrinsics=tensor(k)[None],pose=Pose(position=tensor(pose[:3])[None],quaternion=tensor(pose[3:])[None]),depth_to_meter=1.)
  self.seg.update_camera_projection(obs)
  js=JointState.from_position(tensor(q)[None],joint_names=self.seg.kinematics.joint_names)
  mask,filtered=self.seg.get_robot_mask(obs,js)
  print('depth',v.sum().item(),mask.sum().item(),flush=True)
  return filtered.cpu().numpy().reshape(320,320)
if __name__=='__main__':
 dep=Depth()
 d=np.ones((320,320));d[20:250,80:83]=.7;d[8,8]=.8;d[10,10]=10;d[12,12]=0
 z=dep.process(d,[[280,0,160],[0,280,160],[0,0,1]],[0,0,0,1,0,0,0],[0,-.5,0,-2,0,1.5,0])
 print('spike,invalid,thin',z[8,8],z[10,10],z[12,12],np.count_nonzero(z[20:250,80:83]))
 y,x=np.where(z>0);pts=np.c_[(x-160)/280,(y-160)/280,np.ones_like(x)]*z[y,x,None]
 scene=Scene(mesh=[_voxelized_scene_mesh(pts.astype('f'),voxel_size_m=.012)])
 print('scene',len(scene.mesh))

