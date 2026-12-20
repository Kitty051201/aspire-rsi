import os,random,hashlib,json,sys
from pathlib import Path
import numpy as np
from safety_bridge import ScoredEnvironment,evaluate_all_constraints
from libero.libero.envs.utils import SceneRandomizer
from libero.libero.envs import env_wrapper as w
from robosuite.utils.mjmod import LightingModder
from PIL import Image
def stream(seed,*names):return int(hashlib.sha256(str((seed,*names)).encode()).hexdigest()[:8],16)
def config(i):
 seed=2026121801+i
 r=SceneRandomizer('kitchen_table',enable_view_random=True)
 random.seed(stream(seed,'scene'));a=r.get_random_config()
 random.seed(stream(seed,'camera'));b=r.get_random_config()
 extra=random.Random(stream(seed,'extra')).sample(['alphabet_soup','butter','cream_cheese','chocolate_pudding'],2)
 return dict(development_case_index=i,seed=seed,official_saved_state_id=None,init_mode='seeded',scene=list(a[:3]+b[3:-1])+[{}],lighting=stream(seed,'light'),noise=['motion','gaussian','zoom','fog','glass'][i//2],severity=[1,10][i%2],extra=extra,layout=stream(seed,'layout'),task='obstacle_avoidance_human_L0:2')
def create(c):
 src=Path(os.environ['TASK']).read_text()
 for j,(obj,box) in enumerate(zip(c['extra'],['0.12 -0.18 0.22 -0.08','0.20 0.04 0.26 0.14'])):
  src=src.replace('(:regions',f'(:regions\n (added{j} (:target kitchen_table) (:ranges (({box}))) (:yaw_rotation ((0.0 0.0))))').replace('(:objects',f'(:objects\n {obj}_1 - {obj}\n').replace('(:init',f'(:init\n (On {obj}_1 kitchen_table_added{j})')
 p=Path(os.environ["BUS"])/Path("case.bddl");p.write_text(src)
 SceneRandomizer.get_random_config=lambda self:tuple(c['scene'])
 random.seed(c['layout']);np.random.seed(c['layout'])
 e=ScoredEnvironment(bddl_file_name=str(p),random_init=True,controller='JOINT_POSITION',camera_names=['agentview','robot0_eye_in_hand'],camera_heights=384,camera_widths=384,camera_depths=True,control_freq=20,horizon=615)
 e.seed(c['layout']);e.reset();s=e.native.env.sim
 LightingModder(s,random_state=np.random.RandomState(c['lighting']),randomize_active=False).randomize()
 for _ in range(5):o=e.step(np.r_[np.zeros(7),-1])[0]
 assert not any(r['violated'] for r in evaluate_all_constraints(e.native.env))
 e.install_contact_monitor();e.recording=True
 return e,o
def noisy(c,o,t):
 old=np.random.get_state();np.random.seed(stream(c['seed'],'agentview',t))
 f=getattr(w,c['noise']+('_blur' if c['noise']!='fog' else ''))
 if c['noise']=='glass':from glass import glass_blur as f
 a=np.asarray(f(Image.fromarray(o['agentview_image']),c['severity']),dtype=np.uint8)
 np.random.set_state(old)
 return a[::-1].copy()
def fingerprint(c,e,o):
 s=e.native.env.sim;m=s.model
 return {k:hashlib.sha256(a.tobytes()).hexdigest() for k,a in dict(layout=s.data.body_xpos,lighting=m.light_diffuse,texture=m.tex_data,camera=np.c_[s.data.cam_xpos,s.data.cam_xmat],image=noisy(c,o,0),depth=o['agentview_depth']).items()}
