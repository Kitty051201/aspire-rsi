from config import *
import numpy as np, safety_bridge as sb, independent_initialization_v9 as ini
from libero.libero.envs import env_wrapper as ew
from cap_harness.libero.adapter import LiberoAdapter as LA,CAMERA_NAMES
from PIL import Image
from robosuite.utils.camera_utils import get_real_depth_map
rows=json.loads(Path(__file__).with_name('cases.json').read_text())
neutral=[0.]*7+[-1.]
def setup(i):
 r=rows[i];seed=r['seed']
 random.seed(seed);np.random.seed(seed)
 import ctypes;ctypes.CDLL(None).srand(seed)
 orig=SceneRandomizer.get_random_config
 SceneRandomizer.get_random_config=lambda self:(r['scene_xml'],r['scene_properties'],0,*r['views'],{})
 try:e=sb.ScoredEnvironment(bddl_file_name=r['bddl'],random_init=True,camera_names=list(CAMERA_NAMES),camera_heights=r['resolution'],camera_widths=r['resolution'],camera_depths=True,controller=r['controller'],control_freq=r['frequency'],horizon=1000)
 finally:SceneRandomizer.get_random_config=orig
 d=e.native.env
 assert d.scene_xml==r['scene_xml'] and d.horizon_view==r['views'][1]
 random.seed(seed);e.seed(seed)
 o=d.reset()
 return ini.initialize(r,sb,(e,o,{}),neutral_action=neutral)
def obs(e,o,i,t):
 s=e.native.env.sim
 B=np.linalg.inv(LA._body_transform(s,'robot0_link0'))
 x=dict(q=o['robot0_joint_pos'].copy(),fingers=o['robot0_gripper_qpos'].copy(),tcp=B@LA._body_transform(s,'robot0_right_hand'),grip=B@LA._body_transform(s,'gripper0_eef'),t=t)
 for j,c in enumerate(CAMERA_NAMES):
  im=o[c+'_image']
  if j==0:
   r=rows[i];n=r['noise'];old=np.random.get_state();np.random.seed(stream(r['seed'],c,t))
   try:
    if n['official_type']=='glass':
     from fast import glass_blur
     im=glass_blur(Image.fromarray(im),n['severity']).astype('uint8')
    else:im=getattr(ew,dict(fog='fog').get(n['official_type'],n['official_type']+'_blur'))(Image.fromarray(im),n['severity']).astype('uint8')
   finally:np.random.set_state(old)
  x['rgb'+str(j)]=im[::-1].copy()
  x['depth'+str(j)]=get_real_depth_map(s,o[c+'_depth'][::-1,:,0]).astype('float32')
  x['T'+str(j)]=B@LA._camera_transform(s,c)@np.diag([1,-1,-1,1])
  x['F'+str(j)]=.5*len(im)/np.tan(np.radians(LA._camera_fovy(s,c))/2)
 return x
