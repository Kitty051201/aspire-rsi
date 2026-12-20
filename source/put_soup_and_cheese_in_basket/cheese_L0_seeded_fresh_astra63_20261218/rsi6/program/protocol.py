from scene import extend,taskfile
from host import *
from libero.libero.envs import bddl_base_domain as b, env_wrapper as w
from safety_bridge import ScoredEnvironment,evaluate_all_constraints
import numpy as np,random,hashlib,json,sys
from PIL import Image
def stream(*args):
 return int(hashlib.sha256(str(args).encode()).hexdigest()[:8],16)
def config(i):
 seed=2026121801+i
 opts=dict(enable_random_scene=True,enable_view_random=True,enable_image_noise=True,noise_type=[['motion','gaussian','zoom','fog','glass'][i//2]],noise_severity=[1+9*(i%2)]*2)
 r=b.SceneRandomizer('floor',**opts)
 random.seed(stream(seed,'scene'))
 x=r.get_random_config()
 while not x[0] or '/lights/' not in x[0]:x=r.get_random_config()
 random.seed(stream(seed,'texture'))
 tex=r.get_random_config()
 from libero.libero.envs.arenas.style import FLOOR_STYLE,WALL_STYLE
 from pathlib import Path
 textures=Path(b.__file__).parent.parent/"assets/scenes/textures"
 def installed(t):return all((textures/x).is_file() for x in [FLOOR_STYLE.get(t["floor_style"],"missing"),WALL_STYLE.get(t["wall_style"],"missing")])
 while tex[0] or not installed(tex[1]) or not all(v.islower() for v in tex[1].values()):tex=r.get_random_config()
 x=(x[0],tex[1])
 random.seed(stream(seed,'camera'))
 y=r.get_random_config()
 return dict(development_case_index=i,seed=seed,official_saved_state_id=None,init_mode='seeded',layout=stream(seed,'layout'),scene=x[:2]+y[2:],resolution=384)
def make(c):
 s=c['layout']
 random.seed(s);np.random.seed(s)
 old=b.SceneRandomizer
 class Fixed:
  def __init__(self,*a):pass
  def get_random_config(self):return c['scene'][:-1]+[{}]
 b.SceneRandomizer=Fixed
 env=ScoredEnvironment(bddl_file_name=taskfile(c,meta),random_init=True,camera_heights=384,camera_widths=384,camera_depths=True,render_gpu_device_id=0,hard_reset=False,ignore_done=True)
 for sampler in env.native.env.placement_initializer.samplers.values():
  sampler.ensure_object_boundary_in_range=False
 env.seed(s);env.reset()
 env.initial_orientation={n:env.native.env.sim.data.get_joint_qpos(o.joints[0])[3:].copy() for n,o in env.native.env.objects_dict.items() if o.joints}
 for _ in range(5): obs=env.step(np.array([0.]*6+[-1.]))[0]
 b.SceneRandomizer=old
 return env,obs
def noisy(c,obs,cam,t):
 name,level=next(iter(c['scene'][-1].items()))
 state=np.random.get_state()
 np.random.seed(stream(c['seed'],cam,t))
 try:return getattr(w,name if name=='fog' else name+'_blur')(Image.fromarray(obs[cam+'_image'][::-1]),level).astype('uint8')
 finally:np.random.set_state(state)
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:20]
if __name__=='__main__':
 if len(sys.argv)==1:json.dump([config(i) for i in range(10)],open('multi4.json','x'),indent=2)
 else:
  c=json.load(open('multi4.json'))[int(sys.argv[1])]
  e,o=make(c)
  d=e.native.env;sim=d.sim
  print(c, evaluate_all_constraints(d))
  print([digest(x) for x in [sim.data.qpos,sim.model.light_diffuse,sim.model.tex_data,sim.data.cam_xpos,sim.data.cam_xmat,o['agentview_image'],noisy(c,o,'agentview',0),noisy(c,o,'robot0_eye_in_hand',0)]])
  e.close()
