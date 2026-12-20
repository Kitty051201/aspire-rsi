from boot import *
import random, numpy as np, json, hashlib, time, os, torch
from pathlib import Path
from libero.libero.envs import bddl_base_domain as domain,env_wrapper as wrap
from robosuite.utils import camera_utils as cam
from PIL import Image
from contextlib import contextmanager
N=256
cams=['agentview','robot0_eye_in_hand']
def digest(*a):return hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in a)).hexdigest()
def stream(seed,label):return int(hashlib.sha256(f"{seed}/{label}".encode()).hexdigest()[:8],16)
def reset(seed):
 random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
def freeze():
 configs=[]
 for i in range(10):
  seed=2026121801+i
  streams={k:stream(seed,k) for k in ('layout','appearance','camera','noise')}
  r=domain.SceneRandomizer('main_table',enable_view_random=True)
  reset(streams['appearance']); scene=r.get_random_config()[:3]
  reset(streams['camera']); views=r.get_random_config()[3:8]
  configs.append(dict(development_case_index=i,official_saved_state_id=None,seed=seed,streams=streams,scene=scene,views=views,noise=[['motion','gaussian','zoom','fog','glass'][i//2],1+9*(i%2)],init_mode='seeded',size=N,control_hz=20,task_ref=task.task_ref))
 with open('configs.json','x') as f:json.dump(configs,f,indent=2)
def create(i):
 c=json.loads(Path('configs.json').read_text())[i]
 old=domain.SceneRandomizer.get_random_config
 domain.SceneRandomizer.get_random_config=lambda self:(*c['scene'],*c['views'],{})
 reset(c['streams']['layout'])
 try:
  e=ScoredEnvironment(bddl_file_name=str(task.bddl_path),random_init=True,camera_depths=True,camera_heights=N,camera_widths=N,render_gpu_device_id=0,hard_reset=False,control_freq=20)
  reset(c['streams']['layout']); e.seed(c['streams']['layout']); obs=e.reset()
 finally:domain.SceneRandomizer.get_random_config=old
 from repair import restore
 c["repairs"]=restore(e.native.env)
 for _ in range(20):obs=e.step([0.]*6+[-1.])[0]
 e.install_contact_monitor()
 return c,e,obs
def noisy(c,raw,t):
 rng=np.random.get_state()
 np.random.seed(stream(c['streams']['noise'],f'agentview/{t}'))
 try:
  kind,s=c['noise']
  fn=getattr(wrap,kind if kind=='fog' else kind+'_blur')
  return fn(Image.fromarray(raw),s).astype('uint8')
 finally:np.random.set_state(rng)
def observe(c,e,o,t):
 sim=e.native.env.sim
 data=[]
 for k in cams:
  rgb=o[k+'_image']
  if k==cams[0]:rgb=noisy(c,rgb,t)
  depth=cam.get_real_depth_map(sim,o[k+'_depth'].squeeze())
  data.append((rgb[::-1].copy(),depth[::-1].copy(),cam.get_camera_intrinsic_matrix(sim,k,N,N),cam.get_camera_extrinsic_matrix(sim,k)))
 return data
def audit(e):
 d=e.native.env; sim=d.sim
 obj=list(d.objects_dict); print('objects',obj)
 print('initial',d.parsed_problem.get('initial_state'),evaluate_all_constraints(d))
 print('pairs',set(tuple(sim.model.body_id2name(sim.model.geom_bodyid[g]) for g in (x.geom1,x.geom2)) for x in sim.data.contact[:sim.data.ncon]))
 print('robot',d.robots[0].base_pos,d.robots[0].controller.ee_pos,d.robots[0].controller.ee_ori_mat)
 print('self geoms',[sim.model.geom_id2name(j) for j in range(sim.model.ngeom) if sim.model.geom_group[j]==0 and any(y in str(sim.model.geom_id2name(j)) for y in ('robot','gripper'))])
if __name__=='__main__':
 if not Path('configs.json').exists():freeze()
 for i in (0,0,1):
  c,e,o=create(i)
  try:
   a=observe(c,e,o,0); m=e.native.env.sim.model
   print(i,digest(e.native.env.sim.data.qpos),digest(m.tex_data,m.light_diffuse),[digest(*b) for b in a])
   if i==0:np.savez("probe.npz",depth=a[0][1],K=a[0][2],T=a[0][3],q=o["robot0_joint_pos"],base=e.native.env.robots[0].base_pos);audit(e);Image.fromarray(a[0][0]).save('prep.png')
  finally:e.close()
