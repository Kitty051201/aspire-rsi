from host import *
from robosuite.utils.camera_utils import get_camera_intrinsic_matrix,get_camera_extrinsic_matrix,get_real_depth_map
def robot(e,o):
    r=e.native.env.robots[0];a=e.native.env.sim.data
    return dict(q=o['robot0_joint_pos'].copy(),tcp=a.site_xpos[r.eef_site_id].copy()-r.base_pos,M=a.site_xmat[r.eef_site_id].copy().reshape(3,3),fingers=o['robot0_gripper_qpos'].copy())
def camera(e,c,o,k,cam):
    s=e.native.env.sim
    T=get_camera_extrinsic_matrix(s,cam);T[:3,3]-=e.native.env.robots[0].base_pos
    return dict(rgb=noisy(c,o,k,cam),depth=get_real_depth_map(s,o[cam+'_depth'][::-1,...,0]),K=get_camera_intrinsic_matrix(s,cam,320,320),T=T,q=o['robot0_joint_pos'].copy())
if __name__=='__main__':
    e,c,o,f=create(0)
    try:
        print(robot(e,o))
        r=e.native.env.robots[0]
        print(r.controller.output_max)
        a=e.native.env.sim.data
        for n in ['gripper0_leftfinger','gripper0_rightfinger','gripper0_hand']:
            print(n,a.get_body_xpos(n)-r.base_pos)
    finally:e.close()
