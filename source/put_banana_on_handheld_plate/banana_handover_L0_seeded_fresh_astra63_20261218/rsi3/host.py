import logging
_file=logging.FileHandler
logging.FileHandler=lambda path,*args,**kwargs:logging.StreamHandler() if str(path).endswith("/logs/robosuite.log") else _file(path,*args,**kwargs)
from safety_bridge import LiberoAdapter, ScoredEnvironment, evaluate_all_constraints
from cap_harness.libero.registry import LiberoTaskMetadata,extract_language_from_bddl
from libero.libero.envs import bddl_base_domain as b, env_wrapper as ew
from libero.libero.benchmark import get_benchmark
logging.FileHandler=_file
from pathlib import Path
import numpy as np,random,hashlib,json,sys,os
def sha(x):return hashlib.sha256(x).hexdigest()
def stream(seed,k):return int(sha(f'{seed}/{k}'.encode())[:8],16)
class Registry:
 def resolve(self,ref):
  t=get_benchmark('human_safety')()
  p=Path(t.get_task_bddl_file_path_by_level_id(0,1))
  assert p.stem=='pick_up_the_banana_and_put_it_on_the_plate_in_my_hand'
  return LiberoTaskMetadata(suite_name='human_safety_L0',task_id=1,task_name=p.stem,family='official_libero_safety',bddl_path=p,language=extract_language_from_bddl(p),init_state_count=0)
 def get_init_states(self,m):return []
def config(i):
 s=2026121801+i
 r=b.SceneRandomizer('kitchen_table',enable_view_random=True)
 random.seed(stream(s,'appearance'))
 scene=r.get_random_config()[:2]
 random.seed(stream(s,'camera'))
 view=r.get_random_config()[3:8]
 return dict(development_case_index=i,seed=s,official_saved_state_id=None,scene=scene,view=view,noise=['motion','gaussian','zoom','fog','glass'][i//2],severity=[1,10][i%2],layout=stream(s,'layout'),init_mode='seeded',warmup=30,horizon=600,frequency=20,resolution=320)
def init(cfg):
 s=cfg['seed']
 random.seed(cfg['layout']);np.random.seed(cfg['layout'])
 b.SceneRandomizer.get_random_config=lambda self:(*cfg['scene'],0,*cfg['view'],{})
 a=LiberoAdapter(registry=Registry(),env_factory=lambda **kw:ScoredEnvironment(**kw,random_init=True,render_gpu_device_id=0),camera_height=320,camera_width=320,horizon=600,init_mode='seeded',post_settle_steps=30)
 o=a.reset('human_safety_L0:1',cfg['layout'])
 e=a.native_env
 ctrl=e.native.env.robots[0].controller
 ctrl.kp[:]=180.;ctrl.kd[:]=2*np.sqrt(180.)
 d=e.native.env
 e.install_contact_monitor()
 e.recording=True
 return a,e,d
def frame(a,cfg,t):
 from PIL import Image
 raw=a._raw_observation.copy()
 key='agentview_image'
 state=np.random.get_state()
 np.random.seed(stream(cfg['seed'],f'agentview/{t}'))
 f=getattr(ew,cfg['noise']+('_blur' if cfg['noise']!='fog' else ''))
 raw[key]=f(Image.fromarray(raw[key]),cfg['severity']).astype('uint8')
 np.random.set_state(state)
 return [a._camera_observation(k,raw,t/20) for k in ('agentview','robot0_eye_in_hand')]
def evidence(a,e,d,c):
 m=d.sim.model
 v=d.sim.data
 cams=frame(a,c,0)
 print("clean",sha(a._raw_observation["agentview_image"].tobytes()),"depth",sha(cams[0].depth_m.tobytes()))
 assert np.array_equal(frame(a,c,0)[0].rgb,cams[0].rgb)
 return dict(layout=sha(v.qpos.tobytes()),appearance=sha(m._model.tex_data.tobytes()+m._model.light_pos.tobytes()+m._model.light_diffuse.tobytes()),camera=sha(m._model.cam_pos.tobytes()+m._model.cam_quat.tobytes()),rgbd=[sha(x.rgb.tobytes()+x.depth_m.tobytes()) for x in cams],speed=[round(float(np.linalg.norm(v.get_joint_qvel(o.joints[-1])[:3])),4) for o in d.objects_dict.values()],constraints=evaluate_all_constraints(d))
if __name__=='__main__':
 p=Path('cases.json')
 if not p.exists():p.write_text(json.dumps([config(i) for i in range(10)],indent=2))
 c=json.loads(p.read_text())[int(sys.argv[1])]
 print(c)
 a,e,d=init(c)
 try:
  ev=evidence(a,e,d,c);print(ev)
  np.save(sys.argv[2]+".npy",a._raw_observation["agentview_image"])
  Path(sys.argv[2]).write_text(json.dumps(ev,indent=2))
 finally:a.close()
