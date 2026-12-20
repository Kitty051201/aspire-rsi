import os,json,random,sys,hashlib,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from safety_bridge import SafetyRegistry,ScoredEnvironment,LiberoAdapter
import logging
_orig=logging.FileHandler
logging.FileHandler=lambda path,*a,**kw:logging.StreamHandler() if str(path).endswith('/logs/robosuite.log') else _orig(path,*a,**kw)
import robosuite
logging.FileHandler=_orig
from libero.libero.envs import bddl_base_domain as domain
from libero.libero.envs.utils import SceneRandomizer
from cap_harness.libero.adapter import CAMERA_NAMES
ROOT=Path.cwd()
def digest(x):
 return hashlib.sha256(x).hexdigest()
def stream(seed,k):
 return int(digest(f'{seed}/{k}'.encode())[:8],16)
def freeze():
 scenes=SceneRandomizer('kitchen_table',enable_view_random=True)
 configs=[]
 for i in range(10):
  s=2026121801+i
  random.seed(stream(s,'appearance'))
  a=scenes.get_random_config()
  random.seed(stream(s,'camera'))
  b=scenes.get_random_config()
  noise=dict(zip(['motion','gaussian','zoom','fog','glass'][i//2:i//2+1],[[1,10][i%2]]))
  configs.append(dict(development_case_index=i,seed=s,official_saved_state_id=None,init_mode='seeded',task='affordance_L0:0',scene=a[:2],camera=b[3:8],noise=noise,robot_init_id=0,appearance_seed=stream(s,'appearance'),camera_seed=stream(s,'camera'),noise_seed=stream(s,'agentview'),resolution=384,control='JOINT_POSITION',hz=20,warmup=25))
 Path('cases.json').write_text(json.dumps(configs,indent=2))
def init(i):
 cfg=json.load(open('cases.json'))[i]
 s=cfg['seed']
 random.seed(s); np.random.seed(s)
 import torch
 torch.manual_seed(42)
 class Fixed(SceneRandomizer):
  def get_random_config(self):return (*cfg['scene'],0,*cfg['camera'],cfg['noise'])
 domain.SceneRandomizer=Fixed
 class Env(ScoredEnvironment):
  ticks=0
  def __init__(self,**kw):
   super().__init__(**kw,random_init=True,render_gpu_device_id=6)
  def step(self,u):
   np.random.seed(stream(cfg['noise_seed'],self.ticks))
   self.ticks+=1
   return super().step(u)
 h=LiberoAdapter(registry=SafetyRegistry(),env_factory=Env,init_mode='seeded',camera_height=384,camera_width=384,post_settle_steps=25,horizon=625)
 obs=h.reset(cfg['task'],s)
 e=h._env
 d=e.native.env
 assert d.noise==cfg['noise'] and d.scene_xml==cfg['scene'][0]
 sim=d.sim
 fp=dict(layout=digest(sim.data.qpos.copy().tobytes()),appearance=digest(sim.model.tex_data.copy().tobytes()+sim.model.light_pos.copy().tobytes()+sim.model.light_diffuse.copy().tobytes()+sim.model.light_dir.copy().tobytes()),calibration=digest(sim.data.cam_xmat.copy().tobytes()+sim.data.cam_xpos.copy().tobytes()),noisy=digest(obs.cameras['agentview'].rgb.tobytes()),depth=digest(obs.cameras['agentview'].depth_m.tobytes()))
 checked={}
 for x,y in [('lemon_1','cutting_board__1_1'),('knife_1','kitchen_table'),('cutting_board__1_1','kitchen_table')]:
  checked[x]=bool(d.check_contact(d.get_object(x),d.get_object(y))) if y!='kitchen_table' else bool(d.check_contact(d.get_object(x),'table_collision'))
 cfg.update(fingerprints=fp,initial_support=checked,repairs=['passive settle 25 instead of 5'])
 cfg['stable']=all(np.linalg.norm(sim.data.get_joint_qvel(d.get_object(x).joints[0])[:3])<.025 for x in checked)
 print(cfg,flush=True)
 e.install_contact_monitor();e.recording=True
 return h,cfg
def packet(h):
 raw=h._raw_observation
 out={'q':raw['robot0_joint_pos'].copy(),'grip':raw['robot0_gripper_qpos'].copy()}
 for j,name in enumerate(CAMERA_NAMES):
  c=h._camera_observation(name,raw,h._env.ticks/20)
  p=c.camera_pose
  for key,v in dict(rgb=c.rgb,depth=c.depth_m,K=c.intrinsics,pos=p.position,quat=p.quaternion_wxyz).items():out[key+str(j)]=v
 return out
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 else:
  h,cfg=init(int(sys.argv[1]))
  Path(sys.argv[2]+'.json').write_text(json.dumps(cfg))
  np.savez(sys.argv[2],**packet(h))
  h.close()

