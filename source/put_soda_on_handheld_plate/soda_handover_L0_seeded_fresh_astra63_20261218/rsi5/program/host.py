import random, logging, os, hashlib, json, sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from safety_bridge import SafetyRegistry, LiberoAdapter, ScoredEnvironment,evaluate_all_constraints
fh=logging.FileHandler
logging.FileHandler=lambda *a,**kw: logging.NullHandler()
ref='human_safety_L0:2'
reg=SafetyRegistry()
meta=reg.resolve(ref)
from libero.libero.envs import bddl_base_domain as domain,env_wrapper as wrap
logging.FileHandler=fh
root=Path.cwd()
def digest(x):return hashlib.sha256(x).hexdigest()
def stream(seed,key):return int(digest(f'{seed}/{key}'.encode())[:8],16)
def config(i):
 s=2026121801+i
 r=domain.SceneRandomizer('kitchen_table',enable_view_random=True)
 random.seed(stream(s,'appearance'))
 a=r.get_random_config()
 random.seed(stream(s,'view'))
 v=r.get_random_config()
 return dict(development_case_index=i,seed=s,official_saved_state_id=None,task=ref,init_mode='seeded',scene=list(a[:3]+v[3:8])+[{}],noise=['motion','gaussian','zoom','fog','glass'][i//2],severity=[1,3][i%2],layout=s,noise_key='sha256(seed/agentview/t)[:8]',appearance=stream(s,'appearance'),view=stream(s,'view'),controller='JOINT_POSITION',frequency=20,resolution=320,warmup=5,bddl=digest(meta.bddl_path.read_bytes()),scoring='contactfix-v2',official_commit='19ec8df23eedfbb9265bafd3e56495fcebfcfcd0')
class Host:
 def __init__(self,i):
  self.cfg=c=json.load(open('cases.json'))[i]
  s=c['seed']
  random.seed(s);np.random.seed(s)
  class R:
   def __init__(self,name):assert name=='kitchen_table'
   def get_random_config(self):return c['scene']
  domain.SceneRandomizer=R
  self.ad=a=LiberoAdapter(registry=reg,env_factory=lambda **kw:ScoredEnvironment(**kw,random_init=True,render_gpu_device_id=6),init_mode='seeded',horizon=605,post_settle_steps=5,camera_width=320,camera_height=320)
  self.obs=a.reset(ref,s)
  self.e=e=a._require_env()
  self.t=0
  self.rgb=self.noise()
  e.install_contact_monitor()
  e.recording=True
 def noise(self):
  c=self.cfg
  state=np.random.get_state()
  np.random.seed(stream(c['seed'],f'agentview/{self.t}'))
  fn=getattr(wrap,c['noise']+('_blur' if c['noise']!='fog' else ''))
  rgb=fn(Image.fromarray(self.ad._raw_observation['agentview_image']),c['severity']).astype(np.uint8)[::-1].copy()
  np.random.set_state(state)
  return rgb
 def fingerprints(self):
  sim=self.e.sim
  return dict(layout=digest(sim.data.qpos.tobytes()),appearance=digest(self.obs.cameras['agentview'].rgb.tobytes()),camera=digest(sim.data.cam_xmat.tobytes()+sim.data.cam_xpos.tobytes()),noisy=digest(self.rgb.tobytes()),depth=digest(self.obs.cameras['agentview'].depth_m.tobytes()))
if __name__=='__main__':
 if sys.argv[1]=='freeze':
  with open('cases.json','x') as f:json.dump([config(i) for i in range(10)],f,indent=2)
 else:
  h=Host(int(sys.argv[1]))
  print(h.fingerprints(),flush=True)
  Image.fromarray(h.rgb).save('probe.png')
  print(h.obs.robot_state)
  print(evaluate_all_constraints(h.e.native.env))
  print([h.e.sim.model.geom_id2name(i) for i in range(h.e.sim.model.ngeom) if h.e.sim.model.geom_group[i]==0][:35])
  h.ad.close()
