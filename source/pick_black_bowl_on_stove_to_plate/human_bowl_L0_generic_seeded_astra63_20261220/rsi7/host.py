import os,sys,json,random,hashlib,numpy as np
from pathlib import Path
from PIL import Image
from unittest.mock import patch
import safety_bridge as sb, independent_initialization_v9 as iv
from libero.libero.envs import env_wrapper as ew
from libero.libero.envs.utils import SceneRandomizer
from robosuite.utils.mjmod import LightingModder
def seed(*x):return int(np.random.SeedSequence(x).generate_state(1)[0])
def digest(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()[:20]
def mapping():
 bddl=next(Path(os.environ['SAFETY_REPO']).glob('libero/libero/bddl_files/obstacle_avoidance_human/L0/*bowl*stove*.bddl'))
 rows=[]
 for i in range(10):
  s=2026121801+i
  streams={n:seed(s,j) for j,n in enumerate(['layout','appearance','camera','light','noise'])}
  random.seed(streams['appearance'])
  xml,props,*_=SceneRandomizer('main_table').get_random_config()
  random.seed(streams['camera'])
  views=SceneRandomizer('main_table',enable_view_random=True).get_random_config()[3:8]
  rows.append(dict(development_case_index=i,seed=s,streams=streams,init_mode='seeded',official_saved_state_id=None,task_ref='obstacle_avoidance_human_L0:0',bddl=str(bddl),scene_xml=xml,scene_properties=props,views=views,noise=dict(official_type=['motion','gaussian','zoom','fog','glass'][i//2],severity=[1,10][i%2]),extra_objects=[],lighting='LightingModder continuous defaults, active fixed',controller='OSC_POSE',hz=20,resolution=320))
 return rows
def initialize(r):
 s=r['streams']
 random.seed(s['layout']);np.random.seed(s['layout'])
 with patch.object(SceneRandomizer,'get_random_config',return_value=(r['scene_xml'],r['scene_properties'],0,*r['views'],{})):
  e=sb.ScoredEnvironment(bddl_file_name=r['bddl'],random_init=True,camera_heights=320,camera_widths=320,camera_depths=True,hard_reset=False,horizon=1200,control_freq=20)
  e.seed(s['layout']);random.seed(s['layout']);o=e.reset()
 d=e.native.env;m=d.sim.model
 LightingModder(d.sim,random_state=np.random.RandomState(s['light']),randomize_active=False).randomize()
 fp=dict(texture=digest(m.tex_data),lights=[getattr(m,'light_'+k).tolist() for k in ['pos','dir','ambient','specular','diffuse']])
 corrections=[]
 for rel in d.parsed_problem['initial_state']:
  if len(rel)!=3 or rel[0]!='on' or rel[2].startswith('main_table') or rel[2] not in d.object_sites_dict:continue
  n,sup=rel[1:];a=d.sim.data;site=a.get_site_xpos(sup).copy()
  j=d.get_object(n).joints[0];v=a.get_joint_qpos(j).copy();before=v.copy()
  local=a.get_site_xmat(sup)@(v[:3]-site)
  if np.any(np.abs(local[:2])>=d.object_sites_dict[sup].size[:2]):
   v[:2]=site[:2];a.set_joint_qpos(j,v);d.sim.forward()
   corrections.append(dict(object=n,support=sup,before=before.tolist(),after=v.tolist(),reason='invalid sampled XY outside prescribed site; reset XY to sampled fixture site before v9'))
 e,o,fp,info=iv.initialize(r,sb,created_environment=(e,o,fp))
 info['repairs']=corrections+info['repairs']
 info['fixture_On']={rel[1]:bool(d._eval_predicate(rel)) for rel in d.parsed_problem['initial_state'] if rel[0]=='on' and not rel[2].startswith('main_table')}
 if not all(info['fixture_On'].values()):
  e.close();raise ValueError('Invalid fixture support '+str(info['fixture_On']))
 return e,o,fp,info
def rgb(r,o,t,k=0):
 x=o[['agentview_image','robot0_eye_in_hand_image'][k]]
 state=np.random.get_state()
 try:
  np.random.seed(seed(r['streams']['noise'],k,t))
  n=r['noise']['official_type']
  f=getattr(ew,n if n=='fog' else n+'_blur')
  return np.ascontiguousarray(f(Image.fromarray(x),r['noise']['severity']).astype('uint8')[::-1])
 finally:np.random.set_state(state)
def controlled(e):
 d=e.native.env;s=d.sim;m=s.model
 a,b=d.parsed_problem['constraints']
 obj=d.get_object(a[1]);j=obj.joints[0];q=s.data.get_joint_qpos(j).copy()
 gid=m.geom_name2id(obj.contact_geoms[0])
 def check():
  return [(x['native_violated'],x['violated']) for x in sb.evaluate_all_constraints(d)]
 out={'apart':check()}
 for name,targets in [('arm',[g for g in range(m.ngeom) if 'robot' in (m.geom_id2name(g) or '') and m.geom_group[g]==0]),('finger',[g for g in range(m.ngeom) if 'gripper' in (m.geom_id2name(g) or '') and m.geom_group[g]==0]),('bowl',[m.geom_name2id(x) for x in d.get_object(b[1]).contact_geoms])]:
  for target in targets[::-1]:
   p=s.data.get_joint_qpos(j).copy();p[:3]+=s.data.geom_xpos[target]-s.data.geom_xpos[gid];s.data.set_joint_qpos(j,p);s.forward()
   if any(target in [c.geom1,c.geom2] and gid in [c.geom1,c.geom2] for c in s.data.contact[:s.data.ncon]):
    out[name]=[m.geom_id2name(target),check()];break
  if name=='finger':
   e.install_contact_monitor();e.recording=True;s.step()
   out['short']=dict(first=e.first_substep,latched=list(e.substep_violations));e.recording=False
  s.data.set_joint_qpos(j,q);s.forward()
 out['after']=check()
 return out
if __name__=='__main__':
 if sys.argv[1]=='freeze':
  with open('cases.json','x') as f:json.dump(mapping(),f,indent=2)
 else:
  i=int(sys.argv[1]);r=json.load(open('cases.json'))[i]
  e,o,fp,init=initialize(r)
  try:
   m=e.native.env.sim
   fp.update(camera=digest(np.r_[m.data.cam_xpos.ravel(),m.data.cam_xmat.ravel(),m.model.cam_fovy]),rgb=[digest(rgb(r,o,0,k)) for k in range(2)],depth=digest(o['agentview_depth']))
   print(fp,init,flush=True)
   if i==0:print(controlled(e),flush=True)
   Path(sys.argv[2]+'.json').write_text(json.dumps(fp))
  finally:e.close()
