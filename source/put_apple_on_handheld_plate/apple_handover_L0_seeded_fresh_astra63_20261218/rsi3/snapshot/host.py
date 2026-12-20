from pathlib import Path
import os,random,json,hashlib,sys
import numpy as np
from safety_bridge import ScoredEnvironment,LiberoAdapter,LiberoTaskMetadata,extract_language_from_bddl,evaluate_all_constraints
import logging
_fh=logging.FileHandler
logging.FileHandler=lambda path,*args,**kw:_fh(os.devnull if str(path).endswith("/robosuite.log") else path,*args,**kw)
from libero.libero.envs.utils import SceneRandomizer
from libero.libero.benchmark import get_benchmark
from robosuite.utils.mjmod import LightingModder,TextureModder
ROOT=Path(__file__).resolve().parent
def digest(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
def stream(s,k):return int(hashlib.sha256(f'{s}/{k}'.encode()).hexdigest()[:8],16)
def config(i):
 s=2026121801+i
 t=['motion','gaussian','zoom','fog','glass'][i//2]
 z=[1,10][i%2]
 random.seed(stream(s,'scene'))
 a=SceneRandomizer('kitchen_table').get_random_config()
 random.seed(stream(s,'camera'))
 b=SceneRandomizer('kitchen_table',enable_view_random=True,enable_image_noise=True,noise_type=[t],noise_severity=[z,z]).get_random_config()
 return dict(seed=s,development_case_index=i,official_saved_state_id=None,init_mode='seeded',scene=a[0],properties=a[1],view=b[3:8],noise=b[8],streams={k:stream(s,k) for k in ['scene','camera','lighting','texture','python','noise']},lighting='LightingModder from public joint_domain_randomization_v1',texture='TextureModder local rgb/material .15, no skybox',image='official agentview only',controller='JOINT_POSITION',hz=20,warmup=20,size=384,repo='19ec8df23eedfbb9265bafd3e56495fcebfcfcd0')
class Registry:
 def resolve(self,ref):
  suite=get_benchmark('human_safety')()
  task=suite.get_task_by_level_id(0,3)
  path=Path(suite.get_task_bddl_file_path_by_level_id(0,3))
  assert ref=='human_safety_L0:3' and task.name.endswith('pick_up_the_red_apple_and_put_it_on_the_plate_in_my_hand'),task.name
  return LiberoTaskMetadata('human_safety_L0',3,task.name,'official_libero_safety',path,extract_language_from_bddl(path),0)
 def get_init_states(self,m):return []
class Host(ScoredEnvironment):
 def __init__(self,c,**kwargs):
  self.c=c
  orig=SceneRandomizer.get_random_config
  SceneRandomizer.get_random_config=lambda x:(c['scene'],c['properties'],0,*c['view'],c['noise'])
  try:super().__init__(random_init=True,**kwargs)
  finally:SceneRandomizer.get_random_config=orig
  self.index=-21
 def reset(self):
  random.seed(self.c['streams']['python'])
  d=self.native.env
  obs=d.reset()
  assert d.noise==self.c['noise']
  sim=d.sim
  import randomized_transfer_20261218_domain as rnd
  cfg=dict(rnd.CONFIG,cameras={},texture=dict(rnd.CONFIG["texture"],local_rgb_interpolation=.15,local_material_interpolation=.15))
  self.c["streams"].update(texture=rnd.child_seed(self.c["seed"],"textures"),lighting=rnd.child_seed(self.c["seed"],"lighting"))
  rnd.randomize_visuals(d,self.c["seed"],cfg)
  sim.forward()
  return obs
 def step(self,action):
  self.index+=1
  old=np.random.get_state()
  np.random.seed(stream(self.c['streams']['noise'],f'agentview/{self.index}'))
  try:return super().step(action)
  finally:np.random.set_state(old)
def initialize(i):
 c=json.loads((ROOT/'config.json').read_text())[i]
 random.seed(c['streams']['python']);np.random.seed(c['seed'])
 a=LiberoAdapter(registry=Registry(),env_factory=lambda **kw:Host(c,**kw),init_mode='seeded',post_settle_steps=20,horizon=625,camera_width=c['size'],camera_height=c['size'])
 o=a.reset('human_safety_L0:3',c['seed'])
 e=a.native_env; d=e.native.env; m=d.sim.model
 print('robot',o.robot_state,flush=True)
 print('safety',evaluate_all_constraints(d))
 print('init checks',[(n,np.linalg.norm(d.sim.data.get_joint_qvel(obj.joints[-1])[:3]),d.check_contact(obj,d.get_object('kitchen_table'))) for n,obj in d.objects_dict.items()])
 c['fingerprints']=dict(layout=digest(d.sim.data.qpos),light=digest(m.light_diffuse),texture=digest(m.tex_rgb),camera=digest(d.sim.data.cam_xmat),rgb=digest(o.cameras['agentview'].rgb),depth=digest(o.cameras['agentview'].depth_m))
 checks=[d.check_contact(obj,d.get_object("kitchen_table")) for name,obj in d.objects_dict.items() if name not in d.dyn_objects_names]
 speeds=[float(np.linalg.norm(d.sim.data.get_joint_qvel(obj.joints[-1])[:3])) for obj in d.objects_dict.values()]
 c["initialization_check"]=dict(support=checks,stable=max(speeds)<.10,repairs=[],extra_passive_steps=15,dynamic_hold=all(np.linalg.norm(d.sim.data.get_joint_qpos(d.get_object(n).joints[-1])[:3]-d.dyn_object_original_pos[n])<.02 for n in d.dyn_objects_names))
 assert all(checks) and c["initialization_check"]["stable"] and c["initialization_check"]["dynamic_hold"] and not any(r["violated"] for r in evaluate_all_constraints(d)) and not e.check_success(),"initialization rejected"
 ctrl=d.robots[0].controller;ctrl.kp[:]=c["kp"];ctrl.kd[:]=c["kd"]
 e.install_contact_monitor();e.recording=True
 return a,c
if __name__=='__main__':
 if sys.argv[1]=='freeze':
  import randomized_transfer_20261218_domain as rnd
  configs=[config(i) for i in range(10)]
  for c in configs:
   c['streams'].update(texture=rnd.child_seed(c['seed'],'textures'),lighting=rnd.child_seed(c['seed'],'lighting'))
   c['light_settings']=rnd.CONFIG['lighting']
  (ROOT/'config.json').write_text(json.dumps(configs,indent=2))
 else:
  a,c=initialize(int(sys.argv[1]))
  print(json.dumps(c))
  a.close()
