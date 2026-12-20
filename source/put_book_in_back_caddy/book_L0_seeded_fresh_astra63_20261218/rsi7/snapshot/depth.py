import torch,numpy as np
from curobo._src.perception.robot_segmenter import RobotSegmenter,CameraObservation,JointState
from curobo._src.types.pose import Pose
from curobo._src.perception.filter_depth import FilterDepth
from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
from scipy.spatial.transform import Rotation as R
def ten(x):return torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32)
def arr(x):return x.detach().cpu().numpy()
flt=FilterDepth((320,320),depth_minimum_distance=.035,depth_maximum_distance=2.5,flying_pixel_threshold=.08,bilateral_kernel_size=3,bilateral_sigma_depth=.006)
seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.025,use_cuda_graph=False)
seg._ops_dtype=torch.float32
mapper=Mapper(MapperCfg(extent_meters_xyz=(1.6,1.6,1.6),grid_center=ten([.5,0,.2]),voxel_size=.008,truncation_distance=.024,image_height=320,image_width=320))
def run(depth,T,K,q,rgb,**kw):
    clean,valid=flt(ten(depth[None]))
    pose=Pose(position=ten(T[None,:3,3]),quaternion=ten(np.roll(R.from_matrix(T[:3,:3]).as_quat(),1)[None]))
    obs=CameraObservation(depth_image=clean,depth_to_meter=1.,pose=pose,intrinsics=ten(K[None]),rgb_image=ten(rgb[None]).byte())
    seg.update_camera_projection(obs)
    mask,dep=seg.get_robot_mask_from_active_js(obs,JointState.from_position(ten(q[None]),joint_names=seg.kinematics.joint_names))
    obs.depth_image=dep
    mapper.reset();mapper.integrate(camera_observation=obs)
    pts=arr(mapper.extract_occupied_voxels(surface_only=True).centers)
    info=dict(valid=int(valid.sum()),robot=int(mask.sum()),voxels=len(pts))
    print(info,flush=True)
    return arr(dep[0]),pts,info
if __name__=='__main__':
    x=np.ones((1,320,320),np.float32);x[0,10,10]=0;x[0,30,30]=.4;x[0,50:150,70:75]=.65
    y,v=flt(ten(x));print('thin',y[0,10,10],y[0,30,30],y[0,75,70:75])
    run(**np.load('sample.npz'))
