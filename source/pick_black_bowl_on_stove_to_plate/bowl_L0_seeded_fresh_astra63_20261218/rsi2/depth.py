import torch,numpy as np,random
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter,JointState,CameraObservation
from curobo._src.types.pose import Pose
from cap_harness.providers.curobo import service as srv
from cap_harness.providers.wire import encode_numpy,decode_numpy
torch.manual_seed(0);random.seed(0);np.random.seed(0)
seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.018,use_cuda_graph=False)
seg=RobotSegmenter(seg.kinematics,distance_threshold=.018,use_cuda_graph=False,ops_dtype=torch.float32)
f=FilterDepth((256,256),depth_minimum_distance=.03,depth_maximum_distance=2.,flying_pixel_threshold=.45,bilateral_kernel_size=None)
def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def state(q):return JointState.from_position(tensor(q).reshape(-1,7),joint_names=seg.kinematics.joint_names)
def fk(q):
 kin=seg.kinematics.compute_kinematics(state(q))
 return kin.tool_poses.to_dict()['panda_hand'].get_matrix().cpu().numpy().reshape(-1,4,4),kin.robot_spheres.cpu().numpy().reshape(-1,4)
def cloud(depth,K,T,q,base,**kw):
 t=T.copy();t[:3,3]-=base
 z=tensor(depth[None])
 clean,ok=f(z)
 obs=CameraObservation(depth_image=clean,intrinsics=tensor(K[None]),pose=Pose.from_matrix(tensor(t)),depth_to_meter=1.)
 seg.update_camera_projection(obs)
 mask,result=seg.get_robot_mask(obs,state(q))
 obs.depth_image=result
 xyz=obs.get_pointcloud(project_to_pose=True).reshape(256,256,3).cpu().numpy()
 valid=((result>0)&ok.bool()&~mask.bool()).cpu().numpy().reshape(256,256)
 xyz[~valid]=np.nan
 return xyz,dict(input=int((z>0).sum()),clean=int(ok.sum()),robot=int(mask.sum()),valid=int(valid.sum()))
if __name__=='__main__':
 d=dict(np.load('probe.npz'));x,stats=cloud(**d)
 print(stats,np.nanmedian(x.reshape(-1,3),0),fk(d['q'])[0],d['ee']-d['base'],d['R'])
 z=np.ones((1,256,256));z[:,:,120:124]=.62;z[:,33,33]=0;z[:,77,77]=.76;z[:,55,55]=3
 y,v=f(tensor(z));print(y[0,33,33],y[0,77,77],y[0,55,55],(y[:,:,120:124]>.1).sum())
 np.save('cloud.npy',x)

