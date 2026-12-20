import logging
_orig=logging.FileHandler
logging.FileHandler=lambda filename,*a,**kw:_orig("/dev/null" if str(filename).endswith("/robosuite.log") else filename,*a,**kw)
import numpy as np,os,random,json,time,sys,hashlib,subprocess
from pathlib import Path
from PIL import Image
from safety_bridge import SafetyRegistry,ScoredEnvironment,evaluate_all_constraints
from libero.libero.envs import env_wrapper as ew
from libero.libero.envs.bddl_base_domain import BDDLBaseDomain,SceneRandomizer
from robosuite.utils.camera_utils import get_camera_intrinsic_matrix,get_camera_extrinsic_matrix,get_real_depth_map
N=384
cams=['agentview','robot0_eye_in_hand']
meta=SafetyRegistry().resolve('human_safety_L0:0')
assert 'akita_black_bowl_next' in meta.task_name
def stream(*args):return int(np.random.SeedSequence(args).generate_state(1)[0])
def freeze(i):
 s=2026121801+i
 r=SceneRandomizer('main_table',enable_view_random=True)
 rows=[d for d in r.data if ('/lights/' in d['scene_xml'])==bool(i%2)]
 scene=random.Random(stream(s,1)).choice(rows)
 random.seed(stream(s,2))
 view=r.get_random_config()[3:8]
 return dict(seed=s,development_case_index=i,official_saved_state_id=None,task_ref=meta.task_ref,init_mode='seeded',scene=scene,view=view,noise=['motion','gaussian','zoom','fog','glass'][i%5],severity=[1,10][i//5],noise_stream='SeedSequence(seed,3,camera_index,step)',camera_size=N,control_freq=20,warmup=10,repairs=[])
def rgb(o,c,k,p):
 state=np.random.get_state()
 np.random.seed(stream(p['seed'],3,cams.index(c),k))
 f=getattr(ew,p['noise']+('_blur' if p['noise']!='fog' else ''))
 try:return np.asarray(f(Image.fromarray(o[c+'_image']),p['severity']),np.uint8)[::-1].copy()
 finally:np.random.set_state(state)
def init(p):
 def config(d,*a,**kw):
  d.scene_xml=p['scene']['scene_xml']
  d.scene_properties={k:p['scene'][k] for k in ('floor_style','wall_style')}
  d.robot_init_id=0
  d.vertical_view,d.horizon_view,d.scale_factor,d.end_point_vertical,d.end_point_rot=p['view']
  d.noise={}
 BDDLBaseDomain._domain_randomization=config
 s=p['seed'];random.seed(s);np.random.seed(s)
 e=ScoredEnvironment(bddl_file_name=str(meta.bddl_path),camera_heights=N,camera_widths=N,camera_depths=True,render_gpu_device_id=0,control_freq=20)
 e.seed(s);random.seed(s);o=e.reset()
 d=e.native.env
 for k in range(p['warmup']):o=e.step([0.]*6+[-1.])[0]
 sim=d.sim
 def h(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()[:20]
 fp=dict(layout=h(sim.data.qpos),light=h(sim.model.light_diffuse),texture=h(sim.model.tex_data))
 for c in cams:
  fp[c]=[h(get_camera_intrinsic_matrix(sim,c,N,N)),h(get_camera_extrinsic_matrix(sim,c)),h(o[c+'_image']),h(rgb(o,c,0,p))]
 print(fp,evaluate_all_constraints(d),flush=True)
 return e,o,fp
if __name__=='__main__':
 cfg=[freeze(i) for i in range(10)]
 Path('configs.json').write_text(json.dumps(cfg,indent=2))
 out=[]
 for i in [0,0,1]:
  e,o,fp=init(cfg[i]);out.append(fp)
  print(o.keys(),e.native.env.robots[0].base_pos,flush=True)
  Image.fromarray(rgb(o,'agentview',0,cfg[i])).save(f'check{i}.png')
  e.close()
 assert out[0]==out[1] and out[0]!=out[2]
 Path('checks.json').write_text(json.dumps(out,indent=2))
def observe(e,o,k,p):
 d=e.native.env
 sim=d.sim
 base=d.robots[0].base_pos.copy()
 pose=get_camera_extrinsic_matrix(sim,cams[0]);pose[:3,3]-=base
 c=cams[0]
 return dict(q=o['robot0_joint_pos'],x=o['robot0_eef_pos']-base,quat=o['robot0_eef_quat'],finger=o['robot0_gripper_qpos'],depth=get_real_depth_map(sim,o[c+'_depth'].squeeze()[::-1].copy()),rgb=rgb(o,c,k,p),T=pose,K=get_camera_intrinsic_matrix(sim,c,N,N))
