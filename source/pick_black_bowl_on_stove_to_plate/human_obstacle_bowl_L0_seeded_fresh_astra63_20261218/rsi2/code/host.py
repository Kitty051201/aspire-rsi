import logging
_original=logging.FileHandler._open
def _local(self):
 if self.baseFilename.endswith("/aspire/logs/robosuite.log"):self.baseFilename="/dev/null"
 return _original(self)
logging.FileHandler._open=_local
import numpy as np, os, random, torch, json, hashlib, sys, xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
from safety_bridge import ScoredEnvironment,evaluate_all_constraints
from libero.libero.envs import env_wrapper as ew
from libero.libero.envs.utils import SceneRandomizer
D=Path(os.environ['D'])
R=Path(os.environ['SAFETY_REPO'])/'libero/libero'
a=json.loads((D/'assignment.json').read_text())
path=R/'bddl_files/obstacle_avoidance_human/L0'/(a['official_task_name']+'.bddl')
cams=['agentview','robot0_eye_in_hand']
N=384
def sha(x):return hashlib.sha256(x).hexdigest()
def stream(s,k):return int(sha(f'{s}/{k}'.encode())[:8],16)
def seed(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
 torch.backends.cudnn.benchmark=False
 torch.backends.cudnn.deterministic=True
def config(i):
 s=a['seeds'][i]
 sources={k:stream(s,k) for k in ['scene','light','view','image','layout']}
 rand=SceneRandomizer('main_table',enable_view_random=True,enable_random_scene=False)
 seed(sources['view'])
 view=rand.get_random_config()[3:8]
 sc=random.Random(sources['scene']).choice([x for x in rand.data if '/lights/' not in x['scene_xml']])
 light=random.Random(sources['light']).choice([x for x in rand.data if '/lights/' in x['scene_xml']])['scene_xml']
 lights=[l.attrib for l in ET.parse(R/'assets'/light).iter('light')]
 return dict(seed=s,development_case_index=i,official_saved_state_id=None,official_task_ref=a['official_task_ref'],init_mode='seeded',streams=sources,scene=sc,light=light,lights=lights,view=view,noise=['motion','gaussian','zoom','fog','glass'][i//2],severity=[1,3][i%2],controller='JOINT_POSITION',hz=20,max_steps=600,resolution=N,bddl_sha256=sha(path.read_bytes()),repo='19ec8df23eedfbb9265bafd3e56495fcebfcfcd0')
def rgb(c,raw,t,cam='agentview'):
 x=raw[cam+'_image']
 if cam=='agentview':
  st=np.random.get_state()
  np.random.seed(stream(c['streams']['image'],f'{cam}/{t}'))
  fn=getattr(ew,c['noise']+('_blur' if c['noise']!='fog' else ''))
  x=fn(Image.fromarray(x),c['severity']).astype('uint8')
  np.random.set_state(st)
 return x[::-1].copy()
def init(i):
 c=json.loads((D/'config.json').read_text())[i]
 sc=c['scene']
 orig=SceneRandomizer.get_random_config
 SceneRandomizer.get_random_config=lambda self:(sc['scene_xml'],{k:v for k,v in sc.items() if k!='scene_xml'},0,*c['view'],{})
 seed(c['streams']['layout'])
 try:
  e=ScoredEnvironment(bddl_file_name=str(path),random_init=True,controller=c['controller'],camera_depths=True,camera_names=cams,camera_heights=N,camera_widths=N,control_freq=20,horizon=610,hard_reset=False,render_gpu_device_id=6)
  seed(c['streams']['layout'])
  from repair import reset
  raw,repairs=reset(e)
 finally:SceneRandomizer.get_random_config=orig
 d=e.native.env;m=d.sim.model;y=d.sim.data
 for j,l in enumerate(c['lights']):
  m.light_castshadow[j]=int(l["castshadow"]=="true");m.light_directional[j]=int(l["directional"]=="true")
  for k in ['pos','dir','diffuse','specular']:
   v=np.fromstring(l[k],sep=' ')
   getattr(m,'light_'+k)[j]=v/np.linalg.norm(v) if k=='dir' else v
 for _ in range(5):raw=e.step(np.r_[np.zeros(7),-1])[0]
 from repair import validate
 c["stability"]=validate(e)
 c.update(warmup=5,repairs=repairs,layout=sha(y.body_xpos.tobytes()+y.body_xquat.tobytes()),appearance=sha(m.tex_data.tobytes()+m.light_diffuse.tobytes()+m.light_dir.tobytes()),camera=sha(y.cam_xpos.tobytes()+y.cam_xmat.tobytes()),image=sha(rgb(c,raw,0).tobytes()),depth=sha(raw['agentview_depth'].tobytes()))
 ctrl=d.robots[0].controller
 ctrl.kp[:]=260.;ctrl.kd[:]=2*np.sqrt(260.);c["control_gain"]=[260.,float(2*np.sqrt(260.))]
 return e,c,raw
if __name__=='__main__':
 if not (D/'config.json').exists():(D/'config.json').write_text(json.dumps(list(map(config,range(10))),indent=2))
 e,c,raw=init(0)
 print(c,raw.keys())
 d=e.native.env;m=d.sim.model;y=d.sim.data
 print(d.parsed_problem['constraints'],evaluate_all_constraints(d))
 print([m.geom_id2name(j) for j in range(m.ngeom) if m.geom_group[j]==0 and any(x in str(m.geom_id2name(j)) for x in ('robot','gripper','with_hand'))][:48])
 print([(k,d.get_object(k).joints) for k in d.objects_dict])
 print(raw['robot0_eef_pos'],raw['robot0_joint_pos'])
 Image.fromarray(rgb(c,raw,0)).save('pre.png')
 e.close()
from cap_harness.libero.adapter import LiberoAdapter as L
def observe(e,c,r,t):
 s=e.native.env.sim
 B=np.linalg.inv(L._body_transform(s,'robot0_base'))
 hand=B@L._body_transform(s,'robot0_right_hand')
 out=dict(q=r['robot0_joint_pos'].copy(),grip=r['robot0_gripper_qpos'].copy(),hand=hand,tcp=hand[:3,3]+hand[:3,2]*.097,t=t)
 m=s.model;n=m.vis.map.znear*m.stat.extent;f=m.vis.map.zfar*m.stat.extent
 for k,cam in zip(['ext','wrist'],cams):
  pose=B@L._camera_transform(s,cam)@np.diag([1,-1,-1,1])
  focal=N*.5/np.tan(np.deg2rad(L._camera_fovy(s,cam))*.5)
  z=n/(1-r[cam+'_depth'][::-1].squeeze().astype(float)*(1-n/f))
  out[k]=dict(rgb=rgb(c,r,t,cam),pose=pose,K=np.array([[focal,0,(N-1)/2],[0,focal,(N-1)/2],[0,0,1]]),dep=z.astype('f'))
 return out
