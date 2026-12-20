from host import *
from rpc import call
from robosuite.utils.camera_utils import get_camera_intrinsic_matrix,get_camera_extrinsic_matrix,get_real_depth_map
from scipy.spatial.transform import Rotation
def read(e,o,c,t,name='agentview'):
 s=e.native.env.sim
 K=get_camera_intrinsic_matrix(s,name,384,384)
 M=get_camera_extrinsic_matrix(s,name)
 base=s.data.get_body_xpos('robot0_link0')
 return dict(rgb=noisy(c,o,t) if name=='agentview' else o[name+'_image'][::-1].copy(),depth=get_real_depth_map(s,o[name+'_depth'][::-1].squeeze()),K=K,pos=M[:3,3]-base,quat=np.roll(Rotation.from_matrix(M[:3,:3]).as_quat(),1),q=o['robot0_joint_pos'])
