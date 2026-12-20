import torch,numpy as np,random,uvicorn
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.robot_segmenter import RobotSegmenter,CameraObservation,JointState
from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
from curobo.types import Pose
from cap_harness.providers.curobo import service as S
from cap_harness.providers.wire import encode_numpy as enc,decode_numpy as dec
def seed():
    torch.manual_seed(0);np.random.seed(0);random.seed(0)
seed()
create_planner=S._planner
held=None
def planner(req):
    p=create_planner(req)
    from curobo._src.collision.attachment_manager import AttachmentManager
    p.reset_seed()
    if not hasattr(p,"task_attach"):p.task_attach=AttachmentManager(p.kinematics)
    p.task_attach.detach()
    if held:
        js=S._state(req,p)
        p.task_attach.update(ten(held),js)
        radii=p.compute_kinematics(js).robot_spheres[...,3].flatten()
        assert all(torch.isclose(radii,ten(r)).any() for *_,r in held)
    return p
S._planner=planner
N=384
fil=FilterDepth((N,N),.04,2.,.05,3,1.,.005)
seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.012,use_cuda_graph=False)
seg._ops_dtype=torch.float32
mp=Mapper(MapperCfg(extent_meters_xyz=(2.,2.,2.),grid_center=torch.tensor([.4,0.,.3],device='cuda'),voxel_size=.006,truncation_distance=.018,image_height=N,image_width=N,depth_minimum_distance=.04,depth_maximum_distance=2.))
def ten(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda')
def cpu(a):return a.detach().cpu().numpy()
def joints(q):return JointState.from_position(ten(q).reshape(-1,7),joint_names=seg.kinematics.joint_names)
@S.app.post('/fk')
def fk(x:dict):
    pose=seg.kinematics.compute_kinematics(joints(x['q'])).tool_poses.to_dict()['panda_hand']
    return {'T':cpu(pose.get_matrix()).reshape(-1,4,4).tolist()}
@S.app.post('/map')
def mapping(x:dict):
    depth=ten(dec(x['depth']))[None]
    z,valid=fil(depth)
    cam=CameraObservation(depth_to_meter=1.,depth_image=z,intrinsics=ten(x['K'])[None],pose=Pose.from_matrix(ten(x['T'])[None]),resolution=[N,N],rgb_image=torch.zeros((1,N,N,3),dtype=torch.uint8,device='cuda'))
    seg.update_camera_projection(cam)
    mask,clean=seg.get_robot_mask(cam,joints(x['q']))
    cam.depth_image=clean.float().contiguous()
    mp.reset()
    mp.integrate(camera_observation=cam)
    points=mp.extract_occupied_voxels(surface_only=True).centers
    return dict(depth=enc(cpu(clean)[0]),cloud=enc(cpu(points)),removed=int(mask.sum()),filtered=int((~valid.bool()).sum()),fk=fk(x))
@S.app.post('/route')
def route(x:dict):
    global held
    held=x.pop("held",None)
    seed()
    req=S.PlanRequest(**x)
    result=S._plan(req)
    return dict(q=dec(result.joint_positions_base64).tolist())
z=ten(np.ones((1,N,N)));z[:,100:150,100:105]=.8;z[:,200,200]=0;z[:,201,201]=.4
y,v=fil(z)
print('filter check',y[0,120,100:105],v[0,200,200],v[0,201,201],flush=True)
uvicorn.run(S.app,host='127.0.0.1',port=12418)
