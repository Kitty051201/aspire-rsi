import logging
_orig=logging.FileHandler
logging.FileHandler=lambda p,*a,**k:logging.StreamHandler() if str(p).endswith("robosuite.log") else _orig(p,*a,**k)
import json,os,sys,hashlib,time,random,numpy as np, cv2
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from safety_bridge import ScoredEnvironment
from libero.libero.envs import bddl_base_domain as b,env_wrapper as w
from libero.libero.benchmark import get_benchmark
from robosuite.utils.camera_utils import get_real_depth_map
from PIL import Image
from xml.etree import ElementTree as ET
from datetime import datetime,timezone
root=Path.cwd()
local=Path(__file__).resolve().parent
meta=json.load(open('assignment.json'))
suite=get_benchmark('affordance')()
assert suite.get_task_by_level_id(0,2).name==meta['official_task_name']
path=Path(suite.get_task_bddl_file_path_by_level_id(0,2))
assets=Path(os.environ['SAFETY_REPO'])/'libero/libero/assets'
N=384
def digest(x):return hashlib.sha256(x).hexdigest()
def dump(p,j):
 t=Path(str(p)+'.part');t.write_text(json.dumps(j,indent=2,default=lambda a:a.tolist()));t.replace(p)
def stream(s,k):return int(digest(f'{s}/{k}'.encode())[:8],16)
def config(i):
 s=meta['seeds'][i]
 r=b.SceneRandomizer('main_table',enable_view_random=True)
 random.seed(stream(s,'camera')); cam=r.get_random_config()[3:8]
 tex=random.Random(stream(s,'texture')).choice([v for v in r.data if 'tabletop_table_' in v['scene_xml']])
 light=random.Random(stream(s,'light')).choice([v for v in r.data if '/lights/' in v['scene_xml']])
 lamps=[l.attrib for l in ET.parse(assets/light['scene_xml']).iter('light')]
 return dict(seed=s,development_case_index=i,official_saved_state_id=None,init_mode='seeded',layout=s,texture=tex,light=light,lamps=lamps,camera=cam,noise=['motion','gaussian','zoom','fog','glass'][i//2],severity=[1,10][i%2],noise_stream='sha256(seed/agentview/control_step) first 32 bits',camera_size=N,controller='JOINT_POSITION',hz=20,horizon=600,bddl=digest(path.read_bytes()),task='affordance_L0:2')
from glass import fast
def noisy(img,c,n):
 st=np.random.get_state()
 try:
  np.random.seed(stream(c['seed'],f'agentview/{n}'))
  if c["noise"]=="glass":return fast(img,c["severity"]).astype(np.uint8)
  return np.array(getattr(w,dict(motion='motion_blur',gaussian='gaussian_blur',zoom='zoom_blur',fog='fog',glass='glass_blur')[c['noise']])(Image.fromarray(img),c['severity']),dtype=np.uint8)
 finally:np.random.set_state(st)
def reset(c):
 s=c['seed'];random.seed(s);np.random.seed(s)
 t=c['texture']
 old=b.SceneRandomizer.get_random_config
 b.SceneRandomizer.get_random_config=lambda self:(t['scene_xml'],dict(floor_style=t['floor_style'],wall_style=t['wall_style']),0,*c['camera'],{})
 try:
  e=ScoredEnvironment(bddl_file_name=str(path),camera_names=['agentview','robot0_eye_in_hand'],camera_heights=N,camera_widths=N,camera_depths=True,control_freq=20,controller='JOINT_POSITION',horizon=660,random_init=True,render_gpu_device_id=6)
  e.seed(s);random.seed(s);o=e.reset()
 finally:b.SceneRandomizer.get_random_config=old
 m=e.sim.model
 for k,l in enumerate(c['lamps']):
  for a in ['dir','pos','diffuse','specular','castshadow','directional']:
   getattr(m,'light_'+a)[k]=int(l[a]=='true') if a in ['castshadow','directional'] else np.fromstring(l[a],sep=' ')
 e.sim.forward()
 def pos():return np.array([e.sim.data.get_body_xpos(e.native.env.get_object(obj).root_body).copy() for obj in ('fork_1','milk_1','plate_1','brownie_1')])
 init=pos();last=init
 for j in range(60):
  o=e.step(np.r_[np.zeros(7),-1.])[0];p=pos();drift=np.max(np.linalg.norm(p-last,axis=1));last=p
  if j>=9 and drift<.0002:break
 domain=e.native.env
 support=domain.object_states_dict['brownie_1'].check_contact(domain.object_states_dict['plate_1'])
 print('init',j+1,drift,support,flush=True)
 assert drift<.001 and support and np.max(abs((init-p)[:,:2]))<.12 and not e.check_success()
 e.install_contact_monitor();e.recording=True
 return e,o,dict(warmup=j+1,repairs=[],support=bool(support),drift=drift,layout=digest(init.tobytes()),settled=digest(p.tobytes()),texture=digest(m._model.tex_data.tobytes()),lights=digest(m.light_diffuse.tobytes()+m.light_dir.tobytes()))
def observe(e,o,c,n):
 d=e.sim.data;m=e.sim.model;B=d.get_body_xmat('robot0_base').reshape(3,3).T;origin=d.get_body_xpos('robot0_base')
 q=o['robot0_joint_pos']; pads=np.array([B@(d.get_geom_xpos('gripper0_finger%d_pad_collision'%i)-origin) for i in [1,2]])
 data=dict(q=q,pads=pads,grip=o['robot0_gripper_qpos'])
 for name,prefix in [('agentview',''),('robot0_eye_in_hand','w')]:
  rgb=o[name+'_image']
  if not prefix:rgb=noisy(rgb,c,n)
  rot=B@d.get_camera_xmat(name).reshape(3,3)@np.diag([1,-1,-1]); f=N/2/np.tan(np.deg2rad(m.cam_fovy[m.camera_name2id(name)]/2))
  for k,x in dict(rgb=rgb[::-1].copy(),z=get_real_depth_map(e.sim,o[name+'_depth'][::-1].squeeze().astype(float)),xyz=B@(d.get_camera_xpos(name)-origin),quat=np.roll(R.from_matrix(rot).as_quat(),1),K=np.array([[f,0,(N-1)/2],[0,f,(N-1)/2],[0,0,1]])).items():data[prefix+k]=x
 return data
if __name__=='__main__':
 configs=[config(i) for i in range(10)];dump(local/'cases.json',configs)
 records=[]
 for i in [0,0,1]:
  c=configs[i];e,o,info=reset(c);a=observe(e,o,c,0)
  print(a['q'],a['pads'],a['xyz'],e.native.env.parsed_problem['constraints'],flush=True)
  info.update({k:digest(v.tobytes()) for k,v in a.items()});records.append(info)
  if i==0:np.savez('check.npz',**a);cv2.imwrite('check.jpg',a['rgb'][:,:,::-1])
  e.close()
 dump('repro.json',records);assert records[0]==records[1] and all(records[0][k]!=records[2][k] for k in ['layout','rgb','texture','quat'])
