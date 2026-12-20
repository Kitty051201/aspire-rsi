import logging,os,random,json,hashlib,sys,time
from pathlib import Path
import numpy as np
random.seed(42);np.random.seed(42)
orig=logging.FileHandler
class Local(orig):
 def __init__(self,p,*a,**k):super().__init__('/dev/null' if str(p).endswith('/robosuite.log') else p,*a,**k)
logging.FileHandler=Local
from safety_bridge import SafetyRegistry,ScoredEnvironment,evaluate_all_constraints
import libero.libero.envs.bddl_base_domain as dom
from libero.libero.envs import env_wrapper as ew
from PIL import Image
logging.FileHandler=orig
root=Path(__file__).resolve().parent
ref='obstacle_avoidance_L0:2'
suite=__import__('libero.libero.benchmark',fromlist=['get_benchmark']).get_benchmark('obstacle_avoidance')()
src=Path(suite.get_task_bddl_file_path_by_level_id(0,2))
assert src.stem=='put_both_moka_pots_on_the_stove'
extra={'alphabet_soup':(.17,-.075),'milk':(.24,-.27),'butter':(.26,.27),'cream_cheese':(-.31,.055)}
R=dom.SceneRandomizer
def stream(s,t):return int(hashlib.sha256(f'{s}:{t}'.encode()).hexdigest()[:8],16)
def freeze():
 cfg=[]
 for i,s in enumerate(range(2026121801,2026121811)):
  pool=R('kitchen_table',enable_view_random=True)
  random.seed(stream(s,'camera'))
  *_,v,h,k,a,b,n=pool.get_random_config()
  data=random.Random(stream(s,'scene')).choice([x for x in pool.data if '/lights/' not in x['scene_xml']])
  light=random.Random(stream(s,'light')).choice([x['scene_xml'] for x in pool.data if '/lights/' in x['scene_xml']])
  cfg.append(dict(seed=s,init_mode='seeded',development_case_index=i,official_saved_state_id=None,scene=data,light=light,view=[v,h,k,a,b],noise=['motion','gaussian','zoom','fog','glass'][i//2],severity=[1,10][i%2],task=ref,extra=extra))
 text=src.read_text()
 for name,(x,y) in extra.items():
  text=text.replace('(:regions',f'(:regions\n ({name}_region (:target kitchen_table) (:ranges (({x-.022} {y-.022} {x+.022} {y+.022}))) (:yaw_rotation ((0.0 0.0))))\n').replace('(:objects',f'(:objects\n {name}_1 - {name}\n').replace('(:init',f'(:init\n (On {name}_1 kitchen_table_{name}_region)\n')
 (root/'extended.bddl').write_text(text)
 (root/'cases.json').write_text(json.dumps(cfg,indent=2))
def noisy(c,img,t,cam):
 st=np.random.get_state()
 np.random.seed(stream(c['seed'],f'{cam}:{t}'))
 try:
  if c['noise']=='glass':return fast_glass(img,c['severity']).astype(np.uint8)
  return np.asarray(getattr(ew,c['noise']+('_blur' if c['noise']!='fog' else ''))(Image.fromarray(img),c['severity']),np.uint8)
 finally:np.random.set_state(st)
def make(i):
 c=json.loads((root/'cases.json').read_text())[i]
 s=c['seed']
 random.seed(s);np.random.seed(s)
 class Forced(R):
  def get_random_config(self):
   d=c['scene']
   return d['scene_xml'],{k:d[k] for k in ['floor_style','wall_style']},0,*c['view'],{}
 dom.SceneRandomizer=Forced
 from xml.etree import ElementTree as ET
 from libero.libero.envs.problems.libero_kitchen_tabletop_manipulation import Libero_Kitchen_Tabletop_Manipulation as D
 setup=D._setup_camera
 def scene(self,arena):
  setup(self,arena)
  lights=ET.parse(Path(self.custom_asset_dir)/c['light']).findall('.//worldbody/light')
  assert lights
  for old in arena.worldbody.findall('light'):arena.worldbody.remove(old)
  arena.worldbody.extend(lights)
 D._setup_camera=scene
 e=ScoredEnvironment(bddl_file_name=str(root/'extended.bddl'),random_init=True,camera_heights=320,camera_widths=320,camera_depths=True,render_gpu_device_id=6,hard_reset=False)
 D._setup_camera=setup
 e.seed(s);random.seed(s);o=e.reset()
 o=support(e,c)
 e.install_contact_monitor()
 return e,c,o
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze();print(src);quit()
 e,c,o=make(int(sys.argv[1]))
 sim=e.native.env.sim
 def sha(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
 print(json.dumps(dict(layout=sha(sim.data.qpos),appearance=sha(o['agentview_image']),camera=sha([*sim.data.cam_xpos.flatten(),*sim.data.cam_xmat.flatten()]),noise=sha(noisy(c,o['agentview_image'],0,'agentview')),checks=evaluate_all_constraints(e.native.env))))
 e.close()
def observe(e,c,o,t,cam='agentview'):
 from robosuite.utils.camera_utils import get_camera_intrinsic_matrix,get_camera_extrinsic_matrix,get_real_depth_map
 s=e.native.env.sim
 rgb=noisy(c,o[cam+'_image'],t,cam)[::-1].copy()
 dep=get_real_depth_map(s,o[cam+'_depth'][::-1].squeeze())
 k=get_camera_intrinsic_matrix(s,cam,320,320)
 x=get_camera_extrinsic_matrix(s,cam)
 x[:3,3]-=s.data.get_body_xpos('robot0_base')
 return rgb,dep,k,x,o['robot0_joint_pos'].copy()
def validate(e):
 d=e.native.env;s=d.sim;m=s.model
 names=['moka_pot_1','moka_pot_2','bottle_of_ginger_beer_1','white_place_box_1','flat_stove_1']+[n+'_1' for n in extra]
 ids={m.geom_name2id(g):n for n in names for g in d.get_object(n).contact_geoms}
 contacts=set()
 for z in s.data.contact[:s.data.ncon]:
  a,b=[ids.get(int(g),str(m.geom_id2name(g))) for g in [z.geom1,z.geom2]]
  if a in names or b in names:contacts.add(tuple(sorted([a,b])))
 return sorted(contacts),{n:round(float(s.data.body_xpos[d.obj_body_id[n]][2]),4) for n in names}
def support(e,c):
 d=e.native.env;s=d.sim;m=s.model
 n='bottle_of_ginger_beer_1';w='white_place_box_1'
 obj=d.get_object(n)
 j=obj.joints[0];p=s.data.get_joint_qpos(j).copy();z=p[2]
 anchor=s.data.body_xpos[d.obj_body_id[w]].copy()
 def hit(h):
  p[2]=h;s.data.set_joint_qpos(j,p);s.forward()
  return d.check_contact(obj,d.get_object(w))
 c['repairs']=[]
 if not hit(z):
  hi=z
  for lo in np.arange(z,anchor[2]-.01,-.002):
   if hit(lo):break
   hi=lo
  else:raise RuntimeError('unsupported xy '+str(p[:2]-anchor[:2]))
  for _ in range(12):
   mid=(lo+hi)/2
   if hit(mid):lo=mid
   else:hi=mid
  hit(hi+.0002)
  s.data.set_joint_qvel(j,np.zeros(6));s.forward()
  c['repairs'].append(dict(object=n,delta_z=float(p[2]-z),dx=0,dy=0))
  # Host-only passive test. Freeze the robot for stability diagnostics.
  initial=s.get_state()
  held=s.data.qpos.copy()
  original=p.copy()
  q0=s.data.qacc_warmstart.copy()
  def test(offset):
   s.set_state(initial);s.data.qacc_warmstart[:]=q0
   candidate=original.copy();candidate[:2]+=offset
   s.data.set_joint_qpos(j,candidate);s.forward()
   for trial in range(275):
    s.step()
    s.data.qpos[:9]=held[:9]
    s.data.qvel[:9]=0
   result=s.data.get_joint_qpos(j).copy()
   return d.check_contact(obj,d.get_object(w)) and np.linalg.norm(result[:3]-candidate[:3])<.004 and np.linalg.norm(result[3:]-candidate[3:])<.02 and np.linalg.norm(s.data.get_joint_qvel(j))<.01
  offset=np.zeros(2)
  checks=1
  if not test(offset):
   vector=anchor[:2]-original[:2]
   distance=np.linalg.norm(vector)
   assert distance>0
   for mm in range(1,int(distance*1000)+2):
    offset=vector*min(mm*.001/distance,1)
    checks+=1
    if test(offset):break
   else:raise RuntimeError('no stable support')
  s.set_state(initial);s.data.qacc_warmstart[:]=q0
  p[:2]+=offset
  s.data.set_joint_qpos(j,p);s.forward()
  c['repairs'][-1].update(dx=float(offset[0]),dy=float(offset[1]),passive_physics_checks=checks,substeps_per_check=275)
 for j in range(10):o,*_=e.step([0.]*6+[-1.])
 c['warmup']=10
 c['support'],zs=validate(e)
 assert d.check_contact(obj,d.get_object(w)),(c,zs)
 assert all(any(name in pair and 'table_collision' in pair for pair in c['support']) for name in ['moka_pot_1','moka_pot_2']+[t+'_1' for t in extra])
 assert not any(r['violated'] for r in evaluate_all_constraints(d))
 return o

import numpy as np
def fast_glass(img,severity):
 from libero.libero.envs.env_wrapper import gaussian
 sigma,n,reps={1:(.1,1,1),10:(1.,2,2)}[severity]
 img=np.uint8(gaussian(np.array(img)/255.,sigma=sigma,channel_axis=-1)*255)
 h,w=img.shape[:2]
 i=(np.arange(h-n,n,-1)[:,None]*w+np.arange(w-n,n,-1)).ravel()
 for _ in range(reps):
  dx,dy=np.random.randint(-n,n,size=(len(i),2)).T
  src=i+dy*w+dx
  # The two NumPy row views in the official assignment alias the destination.
  # The source remains unchanged, each destination copies its source at that instant.
  links=np.arange(h*w)
  old=src>i
  links[i[old]]=src[old]
  while True:
   nextlinks=links[links]
   if np.array_equal(nextlinks,links):break
   links=nextlinks
  dst=np.arange(h*w);dst[i]=src
  img=img.reshape(-1,3)[dst[links]].reshape(h,w,3)
 return np.clip(gaussian(img/255.,sigma=sigma,channel_axis=-1),0,1)*255
