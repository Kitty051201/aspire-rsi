import torch,numpy as np,random
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter,CameraObservation,JointState
from curobo.types import Pose
from cap_harness.providers.curobo import service as svc
random.seed(17);torch.manual_seed(17);np.random.seed(17)
seg=RobotSegmenter.from_robot_file("franka.yml",distance_threshold=.018,use_cuda_graph=False)
seg=RobotSegmenter(seg.kinematics,distance_threshold=.018,use_cuda_graph=False,ops_dtype=torch.float32)
f=FilterDepth((384,384),.025,2.,.35,3,1.,.004)
def t(x):return torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32).unsqueeze(0)
def js(q):return JointState.from_position(t(q),joint_names=seg.kinematics.joint_names)
def process(o):
 z,valid=f(t(o['depth']))
 obs=CameraObservation(depth_image=z,intrinsics=t(o['K']),pose=Pose.from_matrix(t(o['T'])),depth_to_meter=1.)
 seg.update_camera_projection(obs)
 mask,clean=seg.get_robot_mask(obs,js(o['q']))
 print('valid',valid.sum().item(),'robot',mask.sum().item())
 return clean[0].cpu().numpy()
def fk(q):
 a=seg.kinematics.compute_kinematics(js(q)).tool_poses.to_dict()['panda_hand']
 return a.position.cpu().numpy().reshape(3),a.quaternion.cpu().numpy().reshape(4)
def plan(q,points,x,w):
 r=svc.PlanRequest(model='panda',arm='a',base_frame='panda_link0',joint_positions={'a':q.tolist()},joint_names={'a':seg.kinematics.joint_names},base_transforms={'a':np.eye(4).tolist()},end_effector_links={'a':'panda_hand'},scene_points_base64=svc.encode_numpy(np.ascontiguousarray(points,np.float32)),voxel_size_m=.008,interpolation_dt_s=.05,target=svc.Target(type='pose',position=list(x),quaternion_wxyz=list(w)))
 return svc.decode_numpy(svc._plan(r).joint_positions_base64)
if __name__=='__main__':
 o=np.load('public.npz')
 z=np.ones((384,384));z[20:70,20:24]=.8;z[100,80]=0;z[88,88]=.6
 a,b=f(t(z))
 print('probe invalid,fly,thin',a[0,100,80],a[0,88,88],b[0,20:70,20:24].sum())
 d=process(o);np.save('clean.npy',d)
 x,w=fk(o['q']);print(x,w,o['x'],o['quat'])
 yy,xx=np.indices(d.shape)
 pts=np.stack([xx*d,yy*d,d],-1)@np.linalg.inv(o['K']).T@o['T'][:3,:3].T+o['T'][:3,3]
 print('plan',plan(o['q'],pts[(d>0)&(pts[:,:,2]>-.06)],x+[.04,.04,0],w).shape)
def route(q,points,x,w):
 from scipy.spatial.transform import Rotation as R
 tcp=np.array([0.,0.,.0965])
 base=x-R.from_quat(np.roll(w,-1)).apply(tcp)
 try:qs=plan(q,points,base,w)
 except svc.HTTPException as ex:
  if ex.status_code==422:return {'reject':str(ex.detail)[:1400]}
  raise
 a=np.asarray([np.r_[u,v] for u,v in (fk(row) for row in qs)])
 return {'x':a[:,:3]+R.from_quat(a[:,[4,5,6,3]]).apply(tcp),'r':a[:,[4,5,6,3]],'q':qs}
