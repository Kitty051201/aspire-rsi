from pathlib import Path
import random,os,json,sys,hashlib,numpy as np
from PIL import Image
from safety_bridge import ScoredEnvironment,evaluate_all_constraints
from cap_harness.libero.adapter import LiberoAdapter as LA,_default_depth_converter,CAMERA_NAMES
from libero.libero.envs import env_wrapper as W,bddl_base_domain as B
from libero.libero.benchmark import get_benchmark
def H(x):
 return hashlib.sha256(x if isinstance(x,bytes) else str(x).encode()).hexdigest()
def seed(s,n):return int(H(str(s)+'/'+n)[:8],16)
a=json.load(open('assignment.json'))
suite=get_benchmark(a['official_suite'])()
path=Path(suite.get_task_bddl_file_path_by_level_id(0,1))
assert path.stem==a['official_task_name']
def config(i):
 s=a['seeds'][i]
 scene=random.Random(seed(s,'appearance')).choice(B.SceneRandomizer('study_table').data)
 random.seed(seed(s,'camera'))
 view=B.SceneRandomizer('study_table',enable_view_random=True,enable_random_scene=False).get_random_config()[3:8]
 return dict(development_case_index=i,seed=s,official_saved_state_id=None,init_mode='seeded',scene=scene,view=view,noise=['motion','gaussian','zoom','fog','glass'][i//2],severity=[1,10][i%2],layout=s,lighting='scene_xml',width=320,control_freq=20,controller='JOINT_POSITION',warmup=5,task=a['official_task_ref'],bddl=H(path.read_bytes()),compat=a['shared_interface_compat'])
def start(c):
 import torch
 s=c['seed']
 random.seed(s);np.random.seed(s);torch.manual_seed(42)
 sc=c['scene']
 B.SceneRandomizer.get_random_config=lambda self:(sc['scene_xml'],{k:sc[k] for k in ('wall_style','floor_style')},0,*c['view'],{})
 e=ScoredEnvironment(bddl_file_name=str(path),random_init=True,camera_names=list(CAMERA_NAMES),camera_heights=c['width'],camera_widths=c['width'],camera_depths=True,controller=c['controller'],control_freq=20,horizon=605,render_gpu_device_id=0)
 e.seed(s);random.seed(s);e.reset()
 d=e.native.env;m=d.sim.model;x=d.sim.data
 for _ in range(5):raw=e.step(np.r_[np.zeros(7),-1])[0]
 e.install_contact_monitor();e.recording=True
 checks=evaluate_all_constraints(d)
 p={n:x.body_xpos[j] for n,j in d.obj_body_id.items()}
 init=dict(layout=H(np.array(list(p.values())).tobytes()+x.qpos.tobytes()),appearance=H(m.tex_data.tobytes()+m.light_diffuse.tobytes()),light=H(m.light_diffuse.tobytes()+m.light_pos.tobytes()),camera=H(x.cam_xpos.tobytes()+x.cam_xmat.tobytes()),repairs=[],initial_contacts=checks,initial_goal=e.check_success())
 print('INIT',init,flush=True)
 return e,raw,init
def observe(e,r,c,t):
 sim=e.native.env.sim;T=np.linalg.inv(LA._body_transform(sim,'robot0_base'))
 out=dict(q=r['robot0_joint_pos'].copy(),g=r['robot0_gripper_qpos'].copy(),tcp=(T@np.r_[r['robot0_eef_pos'],1])[:3],t=t)
 for j,name in enumerate(CAMERA_NAMES):
  im=r[name+'_image'].copy()
  if not j:
   st=np.random.get_state();np.random.seed(seed(c['seed'],name+'/'+str(t)))
   fn=getattr(W,c['noise']+('_blur' if c['noise']!='fog' else ''))
   im=fn(Image.fromarray(im),c['severity']).astype('uint8')
   np.random.set_state(st)
  z=_default_depth_converter(sim,r[name+'_depth'].squeeze())
  f=len(im)*.5/np.tan(np.deg2rad(LA._camera_fovy(sim,name))/2)
  out[name]=(im[::-1].copy(),z[::-1].copy(),T@LA._camera_transform(sim,name)@np.diag([1,-1,-1,1]),f)
 return out
if __name__=='__main__':
 if sys.argv[1]=='freeze':
  json.dump([config(i) for i in range(10)],open('cases.json','x'),indent=2)
 else:
  i=int(sys.argv[1]);c=json.load(open('cases.json'))[i];e,r,init=start(c)
  o=observe(e,r,c,0);im,z,T,f=o['agentview'];init['rgb']=H(im.tobytes());init['depth']=H(z.tobytes())
  print(o['tcp'],o['q'],o['g'],T,f)
  Image.fromarray(im).save('preview%d.jpg'%i)
  json.dump(init,open('check'+sys.argv[2]+'.json','w'))
  e.close()
