import random,torch,numpy as np,uvicorn
from cap_harness.providers.curobo.service import app,decode_numpy,encode_numpy
from curobo._src.perception.robot_segmenter import RobotSegmenter,JointState,CameraObservation
from curobo._src.types.pose import Pose
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
torch.manual_seed(0);np.random.seed(0);random.seed(0)
T=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
N=384
seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.018,use_cuda_graph=False)
seg._ops_dtype=torch.float32
f=FilterDepth((N,N),.04,2.5,.045,3,1.,.003)
mapper=Mapper(MapperCfg(extent_meters_xyz=(2.,2.,1.6),grid_center=T([.5,0,.25]),voxel_size=.006,truncation_distance=.024,image_width=N,image_height=N,depth_minimum_distance=.04,depth_maximum_distance=2.5))
def quality():
 z=T(np.ones((1,N,N)))
 z[:,50:53,20:300]=.78;z[:,80,80]=1.8;z[:,90,90]=0
 a,v=f(z)
 print('quality',a[0,80,80],a[0,90,90],(a[0,50:53,25:290]>.7).float().mean())
quality()
@app.post('/depth')
def process(x:dict):
 dep=T(decode_numpy(x['dep']))[None]
 a,v=f(dep)
 # Preserve thin continuous near-side edges with bilateral support along an axis.
 supported=lambda axis: ((dep-dep.roll(1,axis)).abs()<.005)&((dep-dep.roll(-1,axis)).abs()<.005)
 a=torch.where((a==0)&(dep>.04)&(dep<2.5)&(supported(1)|supported(2)),dep,a)
 ob=CameraObservation(depth_image=a,depth_to_meter=1.,intrinsics=T(x['K'])[None],pose=Pose.from_matrix(T(x['pose'])[None]),rgb_image=torch.zeros((1,N,N,3),device='cuda',dtype=torch.uint8))
 seg.update_camera_projection(ob)
 js=JointState.from_position(T(x['q'])[None],joint_names=seg.kinematics.joint_names)
 mask,b=seg.get_robot_mask_from_active_js(ob,js)
 ob.depth_image=b.float().contiguous()
 mapper.reset();mapper.integrate(camera_observation=ob)
 pts=mapper.extract_occupied_voxels(surface_only=True).centers
 kin=seg.kinematics.compute_kinematics(js)
 return dict(depth=encode_numpy(b[0].cpu().numpy()),scene=encode_numpy(pts.cpu().numpy()),robot=int(mask.sum()),valid=int(v.sum()),fk=kin.tool_poses.to_dict()['panda_hand'].position.tolist())
@app.post('/fk')
def trajectory(x:dict):
 js=JointState.from_position(T(x['q']),joint_names=seg.kinematics.joint_names)
 kin=seg.kinematics.compute_kinematics(js)
 p=kin.tool_poses.to_dict()['panda_hand']
 return dict(pos=p.position.reshape(-1,3).tolist(),rot=p.quaternion.reshape(-1,4).tolist())
uvicorn.run(app,host='127.0.0.1',port=12618)
