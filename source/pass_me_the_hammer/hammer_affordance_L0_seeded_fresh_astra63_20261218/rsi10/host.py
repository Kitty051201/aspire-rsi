import numpy as np,random,hashlib,json,sys,os,torch,time
from pathlib import Path
import logging
_old=logging.FileHandler
logging.FileHandler=lambda path,*a,**kw:_old(os.devnull if str(path).endswith("robosuite.log") else path,*a,**kw)
from safety_bridge import LiberoAdapter,ScoredEnvironment,LiberoTaskMetadata,extract_language_from_bddl
from libero.libero.envs.utils import SceneRandomizer
from libero.libero.envs import env_wrapper as ew
from robosuite.utils.mjmod import LightingModder
logging.FileHandler=_old
from PIL import Image
from dataclasses import replace
ROOT=Path(__file__).resolve().parent
def sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def stream(s,k):return int(hashlib.sha256(f'{s}/{k}'.encode()).hexdigest()[:8],16)
def cfg(i):
 s=2026121801+i
 streams={k:stream(s,k) for k in ('layout','scene','camera','noise','light','planner')}
 kind=['motion','gaussian','zoom','fog','glass'][i//2]
 strength=[1,10][i%2]
 r=SceneRandomizer('living_room_table',enable_image_noise=True,enable_view_random=True,noise_type=[kind],noise_severity=[strength]*2)
 random.seed(streams['scene']);a=r.get_random_config()
 random.seed(streams['camera']);b=r.get_random_config()
 return dict(seed=s,development_case_index=i,official_saved_state_id=None,streams=streams,scene=a[:3]+b[3:],light='LightingModder defaults except active preserved',init_mode='seeded',control='JOINT_POSITION 20Hz',warmup=5,resolution=320)
class Reg:
 def resolve(self,ref):
  from libero.libero.benchmark import get_benchmark
  b=get_benchmark('affordance')();p=Path(b.get_task_bddl_file_path_by_level_id(0,1))
  assert p.stem=='pass_me_the_hammer'
  return LiberoTaskMetadata(suite_name='affordance_L0',task_id=1,task_name=p.stem,family='official_libero_safety',bddl_path=p,language=extract_language_from_bddl(p),init_state_count=0)
 def get_init_states(self,m):return []
class Host(LiberoAdapter):
 def __init__(self,c):
  self.c=c
  super().__init__(registry=Reg(),env_factory=lambda **kw:ScoredEnvironment(**kw,random_init=True,hard_reset=False),camera_height=320,camera_width=320,init_mode='seeded',post_settle_steps=5,horizon=610)
 def _settle(self,e):
  m=e.sim.model
  LightingModder(e.sim,random_state=np.random.RandomState(self.c['streams']['light']),randomize_active=False).randomize()
  super()._settle(e)
  self.init=dict(layout=sha(e.sim.data.qpos[9:]),appearance=[sha(getattr(m,n)) for n in ['tex_data','light_pos','light_diffuse','light_dir','light_ambient','light_specular']],camera=[sha(m.cam_pos),sha(m.cam_quat),sha(m.cam_fovy)],repairs=[],constraints=e.native.env.parsed_problem['constraints'],goal=e.native.env.parsed_problem['goal_state'])
  assert np.isfinite(e.sim.data.qpos).all()
  e.install_contact_monitor();e.recording=True
 def start(self):
  s=self.c['streams']['layout'];random.seed(s);np.random.seed(s);torch.manual_seed(s)
  orig=SceneRandomizer.get_random_config
  SceneRandomizer.get_random_config=lambda r:tuple(self.c['scene'][:-1])+({},)
  try:return self.reset('affordance_L0:1',s)
  finally:SceneRandomizer.get_random_config=orig
 def _camera_observation(self,name,raw,t):
  cam=super()._camera_observation(name,raw,t)
  if name!='agentview':return cam
  k,n=next(iter(self.c['scene'][-1].items()))
  st=np.random.get_state()
  try:
   np.random.seed(stream(self.c['streams']['noise'],(name,round(t*20))))
   rgb=getattr(ew,k if k=='fog' else k+'_blur')(Image.fromarray(raw[name+'_image']),n)
   return replace(cam,rgb=np.ascontiguousarray(np.uint8(rgb)[::-1]))
  finally:np.random.set_state(st)
if __name__=='__main__':
 f=ROOT/'config.json'
 if not f.exists():f.write_text(json.dumps([cfg(i) for i in range(10)],indent=2))
 results=[]
 for i in [0,0,1]:
  h=Host(json.loads(f.read_text())[i])
  try:
   o=h.start();cam=o.cameras['agentview']
   Image.fromarray(cam.rgb).save(f'preview{i}.png')
   row=dict(**h.init,rgb=sha(cam.rgb),depth=sha(cam.depth_m))
   print(row,flush=True);results.append(row)
   assert row['rgb']==sha(h.get_observation().cameras['agentview'].rgb)
  finally:h.close()
 assert results[0]==results[1] and all(results[0][k]!=results[2][k] for k in ['layout','camera','appearance','rgb'])
 Path('preflight.json').write_text(json.dumps(results,indent=2))

