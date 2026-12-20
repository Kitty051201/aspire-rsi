from http.server import BaseHTTPRequestHandler,HTTPServer
import numpy as np,torch,io,traceback,json,random
from cap_harness.providers.curobo import service as S
from curobo.perception import FilterDepth,RobotSegmenter
from curobo.types import CameraObservation,Pose,JointState
from curobo.scene import Scene
from scipy.spatial.transform import Rotation
torch.manual_seed(42);random.seed(42);np.random.seed(42)
def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
F=FilterDepth((320,320),depth_minimum_distance=.035,depth_maximum_distance=2.,flying_pixel_threshold=.45,bilateral_kernel_size=None)
R=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.021,use_cuda_graph=False)
names=['panda_joint'+str(i+1) for i in range(7)]
def depth(q,z,T,f,**kw):
 f=float(f);y,v=F(tensor(z)[None]);K=tensor([[f,0,159.5],[0,f,159.5],[0,0,1]])
 pose=Pose(position=tensor(T[:3,3].copy())[None],quaternion=tensor(np.roll(Rotation.from_matrix(T[:3,:3]).as_quat(),1))[None])
 cam=CameraObservation(depth_image=y,intrinsics=K[None],pose=pose,depth_to_meter=1.)
 R.update_camera_projection(cam)
 mask,d=R.get_robot_mask(cam,JointState.from_position(tensor(q)[None],joint_names=names))
 return dict(depth=d.cpu().numpy().squeeze(),robot=mask.cpu().numpy().squeeze(),valid=v.cpu().numpy().squeeze())
def req(q,pose):
 return S.PlanRequest(base_frame='robot_base',model='panda',joint_positions={'primary':q.tolist()},joint_names={'primary':names},base_transforms={'primary':np.eye(4).tolist()},end_effector_links={'primary':'panda_hand'},arm='primary',target=S.Target(type='pose',position=pose[:3].tolist(),quaternion_wxyz=pose[3:].tolist()),interpolation_dt_s=.025)
def fk(q):
 js=JointState.from_position(tensor(q).contiguous(),joint_names=names)
 p=P.compute_kinematics(js).tool_poses.get_link_pose('panda_hand')
 r=Rotation.from_quat(np.roll(p.quaternion.cpu().numpy().reshape(-1,4),-1,axis=1))
 return p.position.cpu().numpy().reshape(-1,3)+r.apply([0,0,.097])
def plan(q,pose,points,held):
 request=req(q,pose);current=S._state(request,P)
 scene=Scene(mesh=[S._voxelized_scene_mesh(points,voxel_size_m=.009)])
 S._purge_scene_mesh_cache(P);P.update_world(scene);P.reset_seed()
 if len(held):P.attachment_manager.update(tensor(held),current)
 try:
  result=P.plan_pose(S._goal(request,{'primary':request.target},P,current),current)
  route,dt,order=S._trajectory(result,planner=P,current=current)
  route=route[:,[order.index(n) for n in names]];return dict(route=route,tcp=fk(route))
 except S.HTTPException as ex:
  if ex.status_code!=422:raise
  return dict(reason=str(ex.detail))
 finally:
  if len(held):P.attachment_manager.detach('attached_object')
class Handler(BaseHTTPRequestHandler):
 def do_POST(self):
  try:
   args=np.load(io.BytesIO(self.rfile.read(int(self.headers['Content-Length']))))
   data={'/plan':plan,'/depth':depth}[self.path](**args)
   buf=io.BytesIO();np.savez_compressed(buf,**data)
   self.send_response(200);self.end_headers();self.wfile.write(buf.getvalue())
  except Exception as ex:
   traceback.print_exc();self.send_error(500,str(ex)[:90])
test=np.load('input.npz');v=depth(**test)
print('depth',[(k,a.shape,a.sum()) for k,a in v.items()])
P=S._planner(req(test['q'],np.zeros(7)))
print('fk',fk(test['q'][None]),test['tcp'])
HTTPServer(('127.0.0.1',12418),Handler).serve_forever()
