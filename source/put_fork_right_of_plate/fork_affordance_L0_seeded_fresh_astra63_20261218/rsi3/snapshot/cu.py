import random,torch,numpy as np,io,sys,traceback
from http.server import BaseHTTPRequestHandler,HTTPServer
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter
from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
from curobo._src.types.camera import CameraObservation
from curobo.types import JointState,Pose
from cap_harness.providers.curobo import service as S
def seed():
 np.random.seed(0);torch.manual_seed(0);random.seed(0)
seed()
def gpu(x):return torch.tensor(np.ascontiguousarray(x),dtype=torch.float32,device='cuda')[None]
N=384
fil=FilterDepth((N,N),.045,2.,.045,None)
seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.015,use_cuda_graph=False)
seg._ops_dtype=torch.float32
mapper=Mapper(MapperCfg(extent_meters_xyz=(1.4,1.6,1.2),voxel_size=.007,grid_center=torch.tensor([.45,0,.25],device='cuda'),truncation_distance=.025,image_height=N,image_width=N))
names=['panda_joint'+str(i) for i in range(1,8)]
def process(a):
 mapper.reset();result={}
 for p in ('','w'):
  z,valid=fil(gpu(a[p+'z']))
  obs=CameraObservation(depth_image=z,depth_to_meter=1.,pose=Pose(position=gpu(a[p+'xyz']),quaternion=gpu(a[p+'quat'])),intrinsics=gpu(a[p+'K']),rgb_image=gpu(a[p+'rgb']).byte())
  seg.update_camera_projection(obs)
  mask,clean=seg.get_robot_mask(obs,JointState.from_position(gpu(a['q']),joint_names=names))
  result[p+'stats']=[int(valid.sum()),int(mask.sum())]
  obs.depth_image=clean.float().contiguous();result[p+'z']=obs.depth_image[0].cpu().numpy().copy()
  mapper.integrate(camera_observation=obs)
 result['scene']=mapper.extract_occupied_voxels(surface_only=True).centers.cpu().numpy()
 return result
def plan(a):
 seed()
 req=S.PlanRequest(model='panda',arm='primary',base_frame='base',joint_positions=dict(primary=a['q'].tolist()),joint_names=dict(primary=names),base_transforms=dict(primary=np.eye(4).tolist()),end_effector_links=dict(primary='panda_hand'),scene_points_base64=S.encode_numpy(a['points'].astype('f')),voxel_size_m=.009,target=dict(type='pose',position=a['goal'].tolist(),quaternion_wxyz=a['rot'].tolist()))
 try:
  S._planner(req).reset_seed()
  r=S._plan(req)
  return dict(route=S.decode_numpy(r.joint_positions_base64),dt=r.dt_s)
 except S.HTTPException as e:
  if e.status_code==422:return dict(error=str(e.detail))
  raise
class Handler(BaseHTTPRequestHandler):
 def do_POST(self):
  try:
   a=np.load(io.BytesIO(self.rfile.read(int(self.headers['content-length']))))
   result=(plan if self.path=='/plan' else process)(a)
   buf=io.BytesIO();np.savez(buf,**result)
   self.send_response(200);self.end_headers();self.wfile.write(buf.getvalue())
  except Exception:
   traceback.print_exc();self.send_error(500)
if __name__=='__main__':
 if "--check" in sys.argv:
  a=dict(np.load("check.npz"));r=process(a)
  test=np.full((N,N),.7);test[30:280,50:53]=.69;test[45,45]=1.;test[25,25]=0
  zz=fil(gpu(test))[0].cpu().numpy()[0];print('check',r['stats'],r['wstats'],r['scene'].shape,zz[45,45],zz[25,25],(zz[30:280,50:53]>0).sum())
  np.savez('mapped.npz',**r)
 HTTPServer(('127.0.0.1',12618),Handler).serve_forever()
