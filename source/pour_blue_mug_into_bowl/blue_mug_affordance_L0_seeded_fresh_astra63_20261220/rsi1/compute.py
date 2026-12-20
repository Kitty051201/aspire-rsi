import torch,numpy as np,sys,io,random,json,traceback
from http.server import HTTPServer,BaseHTTPRequestHandler
from curobo._src.perception.robot_segmenter import RobotSegmenter,JointState,CameraObservation
from curobo._src.perception.mapper.mapper import Mapper,MapperCfg,Pose
from curobo._src.perception.filter_depth import FilterDepth
from cap_harness.providers.curobo import service as service
from cap_harness.providers.wire import encode_numpy,decode_numpy
torch.manual_seed(0); random.seed(0);np.random.seed(0)
torch.backends.cudnn.benchmark=False
def tensor(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
N=512
f=FilterDepth((N,N),.04,2.,.05,3,1.2,.003)
seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.018,use_cuda_graph=False)
mapper=Mapper(MapperCfg(extent_meters_xyz=(1.4,1.6,1.0),grid_center=tensor([.45,0,.15]),voxel_size=.005,truncation_distance=.015,image_height=N,image_width=N,depth_minimum_distance=.04,depth_maximum_distance=2.))
def process(x):
    torch.manual_seed(0);np.random.seed(0);random.seed(0)
    for planner in service._PLANNERS.values():planner.reset_seed()
    d,v=f(tensor(x['depth'])[None])
    cam=CameraObservation(depth_image=d,intrinsics=tensor(x['K'])[None],pose=Pose.from_matrix(tensor(x['T'])[None]),depth_to_meter=1.,rgb_image=torch.as_tensor(x['rgb'].copy(),device='cuda')[None])
    js=JointState.from_position(tensor(x['q'])[None],joint_names=seg.kinematics.joint_names)
    seg.update_camera_projection(cam)
    mask,clean=seg.get_robot_mask(cam,js)
    print('valid,robot,clean',v.sum(),mask.sum(),clean.max(),flush=True)
    cam.depth_image=clean.float()
    mapper.reset();mapper.integrate(cam)
    obs=mapper.extract_occupied_voxels(surface_only=True).centers
    kin=seg.kinematics.compute_kinematics(js)
    print('map',obs.shape,'fk',kin.tool_poses,flush=True)
    return dict(clean=clean.float().cpu().numpy().squeeze(),cloud=obs.cpu().numpy(),valid=v.cpu().numpy().squeeze(),robot=mask.cpu().numpy().squeeze())
def plan(x):
    m='arm'
    req=service.PlanRequest(base_frame='panda_link0',model='panda',arm=m,joint_positions={m:x['q'].tolist()},joint_names={m:seg.kinematics.joint_names},base_transforms={m:np.eye(4).tolist()},end_effector_links={m:'panda_hand'},scene_points_base64=encode_numpy(x['cloud'].astype(np.float32)),voxel_size_m=.008,target=service.Target(type='pose',position=x['p'].tolist(),quaternion_wxyz=x['quat'].tolist()))
    try:r=service._plan(req)
    except service.HTTPException as exc:return dict(problem=str(exc.detail))
    path=decode_numpy(r.joint_positions_base64)
    fk=seg.kinematics.compute_kinematics(JointState.from_position(tensor(path),joint_names=seg.kinematics.joint_names)).tool_poses.position.reshape(-1,3).cpu().numpy()
    return dict(path=path,fk=fk)
class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            x=np.load(io.BytesIO(self.rfile.read(int(self.headers['Content-Length']))))
            out=process(x) if self.path=='/map' else plan(x)
        except Exception:
            traceback.print_exc();self.send_error(500);return
        buf=io.BytesIO();np.savez(buf,**out)
        self.send_response(200);self.end_headers();self.wfile.write(buf.getvalue())
if __name__=='__main__':
    HTTPServer(('127.0.0.1',12818),Handler).serve_forever()
