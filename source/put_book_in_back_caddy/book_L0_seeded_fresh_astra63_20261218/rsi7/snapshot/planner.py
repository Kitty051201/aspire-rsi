from depth import *
from rpc import serve
from cap_harness.providers.curobo import service as sv
import random
def fk(q):
    state=seg.kinematics.compute_kinematics(JointState.from_position(ten(np.atleast_2d(q)),joint_names=seg.kinematics.joint_names))
    p=state.tool_poses.get_link_pose('panda_hand')
    return arr(p.position),R.from_quat(np.roll(arr(p.quaternion),-1,axis=1)).as_matrix()
def dispatch(op,q,**kw):
    if op=='map':return run(q=q,**kw)
    if op=='fk':return fk(q)
    torch.manual_seed(19);random.seed(19);np.random.seed(19)
    assert not sv._collision_disabled('panda')
    target=sv.Target(type='pose',position=kw['p'].tolist(),quaternion_wxyz=np.roll(R.from_matrix(kw['M']).as_quat(),1).tolist(),frame='base')
    req=sv.PlanRequest(base_frame='base',model='panda',joint_positions={'arm':q.tolist()},joint_names={'arm':['panda_joint%d'%i for i in range(1,8)]},base_transforms={'arm':np.eye(4).tolist()},end_effector_links={'arm':'panda_hand'},scene_points_base64=sv.encode_numpy(kw['pts'].astype('f')),voxel_size_m=.009,arm='arm',target=target)
    for planner in sv._PLANNERS.values():planner.reset_seed()
    try:r=sv._plan(req)
    except sv.HTTPException as ex:
        if ex.status_code==422:return str(ex.detail)[:500]
        raise
    qs=sv.decode_numpy(r.joint_positions_base64)
    return qs,*fk(qs)
serve('cu',dispatch)
