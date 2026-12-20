import random,json,os,hashlib,numpy as np
from pathlib import Path
from safety_bridge import ScoredEnvironment,evaluate_all_constraints
from libero.libero.envs.utils import SceneRandomizer
from libero.libero.envs import env_wrapper as noise
from PIL import Image
from robosuite.utils.camera_utils import get_camera_intrinsic_matrix,get_camera_extrinsic_matrix,get_real_depth_map
B=Path(os.environ['SAFETY_REPO'])/'libero/libero/bddl_files/obstacle_avoidance/L0/put_the_white_yellow_mug_in_the_microwave_and_close_it.bddl'
def recipe(i):
 s=2026121801+i
 rows=SceneRandomizer('kitchen_table').data
 scene=random.Random(s+100).choice([a for a in rows if 'kitchen_table_' in a['scene_xml']])
 cam=random.Random(s+200)
 return dict(development_case_index=i,seed=s,init_mode='seeded',official_saved_state_id=None,scene=scene,lighting_seed=s+400,lighting='LightingModder randomize_active=False',view=[cam.randint(-3,3) for _ in range(4)],noise=['motion','gaussian','zoom','fog','glass'][i//2],severity=[1,10][i%2],task='obstacle_avoidance_L0:4',controller='OSC_POSE',hz=20,commit='19ec8df23eedfbb9265bafd3e56495fcebfcfcd0')
def noisy(c,x,t,k=0):
 st=np.random.get_state()
 np.random.seed([c['seed'],300,t,k])
 fn=c['noise']
 y=getattr(noise,fn if fn=='fog' else fn+'_blur')(Image.fromarray(x),c['severity'])
 np.random.set_state(st)
 return y.astype('uint8')
N=320
def start(c):
 s=c['seed']
 random.seed(s);np.random.seed(s)
 a=c['scene'];v,h,u,r=c['view']
 SceneRandomizer.get_random_config=lambda self:(a['scene_xml'],dict(floor_style=a['floor_style'],wall_style=a['wall_style']),0,v,h,1,u,r,{})
 e=ScoredEnvironment(bddl_file_name=str(B),camera_heights=N,camera_widths=N,camera_depths=True,random_init=True,render_gpu_device_id=4)
 random.seed(s);np.random.seed(s);e.reset()
 from robosuite.utils.mjmod import LightingModder
 LightingModder(e.native.env.sim,random_state=np.random.RandomState(s+400),randomize_active=False).randomize()
 for i in range(10):o=e.step([0.]*6+[-1.])[0]
 return e,o
def digest(*xs):return hashlib.sha256(b''.join(x.tobytes() for x in xs)).hexdigest()
if __name__=='__main__':
 cfg=list(map(recipe,range(10)))
 Path('config.json').write_text(json.dumps(cfg,indent=2))
 for j,i in enumerate([0,0,1]):
  c=cfg[i];e,o=start(c);d=e.native.env;m=d.sim
  print(c,d.parsed_problem['constraints'],o.keys())
  print("clean",digest(o["agentview_image"]),digest(o["agentview_depth"]),flush=True)
  img=noisy(c,o['agentview_image'],0)
  Image.fromarray(img[::-1]).save('view%d.png'%j)
  print(digest(m.data.qpos,m.model.body_pos),digest(m.model.cam_pos,m.model.cam_quat),digest(img),digest(m.model.light_diffuse,m.model.tex_data))
  print(evaluate_all_constraints(d),np.max(abs(m.data.qvel)))
  print([(m.model.geom_id2name(k.geom1),m.model.geom_id2name(k.geom2)) for k in m.data.contact[:m.data.ncon]][:8])
  e.close()
