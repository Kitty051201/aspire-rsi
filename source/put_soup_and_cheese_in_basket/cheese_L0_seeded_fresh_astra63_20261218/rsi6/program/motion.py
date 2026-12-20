from perception_depth import *
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import cKDTree
def fk(q):
 p=seg.kinematics.get_link_poses(gpu(q.reshape(-1,7)),['panda_hand'])
 return p.position.detach().cpu().numpy().reshape(-1,3),Rot.from_quat(p.quaternion.cpu().numpy().reshape(-1,4)[:,[1,2,3,0]]).as_matrix()
def plan(q,points,pos,R,offset):
 req=api.PlanRequest(base_frame='base',model='panda',joint_positions={'primary':q.tolist()},joint_names={'primary':joints},base_transforms={'primary':np.eye(4).tolist()},end_effector_links={'primary':'panda_hand'},scene_points_base64=api.encode_numpy(points.astype('f')),voxel_size_m=.010,arm='primary',target=api.Target(type='pose',position=(pos-R@offset).tolist(),quaternion_wxyz=Rot.from_matrix(R).as_quat()[[3,0,1,2]].tolist()))
 res=api._plan(req)
 route=api.decode_numpy(res.joint_positions_base64)
 xyz,rots=fk(route)
 return xyz+rots@offset,rots,route
