"""Held-out adapter, immutable soda RSI5 policy/vision/engine; compact scoring."""
import argparse,fcntl,hashlib,json,os,runpy,signal,socket,subprocess,sys,tempfile,time,traceback
from pathlib import Path
BASE=Path('/data20t/embodied/why/aspire');SELF=Path(__file__).resolve()
MAP=json.loads((BASE/'runtime/libero-safety/task_directory_map.json').read_text())
TASK=Path(MAP['tasks']['soda_handover_L0_seeded_fresh_astra63_20261218']);CODE=TASK/'rsi5/program';OUT=Path(os.environ.get('ASPIRE_HELDOUT_OUTPUT',str(TASK/'rsi5/测试')))
SIM_GPU=int(os.environ.get('ASPIRE_TEST_SIM_GPU','6'));PERCEPTION_GPU=int(os.environ.get('ASPIRE_TEST_PERCEPTION_GPU','7'))
DINO_PORT=int(os.environ.get('ASPIRE_TEST_DINO_PORT','12612'));SAM_PORT=int(os.environ.get('ASPIRE_TEST_SAM_PORT','12614'))
MANIFEST=json.loads((OUT/'manifest.json').read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)));tmp.replace(p)
def verify():
 for p,h in MANIFEST['frozen_file_sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
def status(i=None,t=0,phase='idle'):
 cases={}
 for j in range(10,20):
  p=OUT/f'state_{j}/evaluation.json'
  if p.exists():
   r=json.loads(p.read_text());cases[j]={k:r.get(k) for k in ['status','steps','safe_success','violation','additional_obstacle_contact']}
 save(OUT/'status.json',dict(task=MANIFEST['task'],version='rsi5',current_case=i,current_steps=t,phase=phase,completed=len(cases),total=10,cases=cases,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
def worker(i):
 import numpy as np,random
 from types import SimpleNamespace
 sys.path.insert(0,str(CODE))
 import host,policy
 import vision
 original_call=vision.call
 def remapped_call(port,path,data):return original_call({12612:DINO_PORT,12614:SAM_PORT}.get(port,port),path,data)
 vision.call=remapped_call;policy.call=remapped_call
 from handover_initialization import initialize
 row=next(c for c in MANIFEST['cases'] if c['test_case_id']==i)
 h=None;engine=None;phase='initializing';extra_first=None;pairs=set()
 result=dict(task=MANIFEST['task'],version='rsi5',test_case_id=i,seed=row['seed'],official_saved_state_id=None,status='invalid',steps=0,safe_success=False,violation=False,configuration_manifest=str(OUT/'manifest.json'),configuration_bddl_sha256=row['bddl_sha256'],configuration_scene_sha256=row['scene_sha256'],frozen_policy_sha256=hashlib.sha256((CODE/'policy.py').read_bytes()).hexdigest(),harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(),effective_layout_seed=row['seed'],effective_noise_seed_recipe='frozen host sha256(seed/agentview/control_step)')
 class End(Exception):pass
 def public():
  o=h.obs;s=o.robot_state
  def camera(cam,rgb):return dict(rgb=rgb,K=cam.intrinsics,p=cam.camera_pose.position,r=cam.camera_pose.quaternion_wxyz,d=cam.depth_m)
  w=o.cameras['robot0_eye_in_hand']
  return dict(t=h.t,q=s.joint_positions['primary'],tcp=s.end_effector_poses['primary'].position,gap=.08*s.gripper_positions['primary'],front=camera(o.cameras['agentview'],h.rgb),wrist=camera(w,w.rgb))
 def log(kind,**kw):
  nonlocal phase
  if kind=='accepted':phase=kw['phase']
  status(i,h.t,phase)
 def act(action):
  if h.t>=600:raise End('budget')
  raw,_,done,_=h.e.step(action);h.t+=1;h.ad._elapsed_steps=h.t;h.ad._raw_observation=raw;h.obs=h.ad.get_observation();h.rgb=h.noise()
  if h.t%20==0:status(i,h.t,phase)
  if done:raise End('violation' if h.e.violated else 'success')
  if h.t==600:raise End('budget')
  return public()
 try:
  status(i,0,'initializing');verify()
  h=host.Host.__new__(host.Host);h.cfg=dict(seed=row['seed'],noise=row['noise']['official_type'],severity=row['noise']['severity'],scene=[row['scene_xml'],row['scene_properties'],0,*row['views'],{}]);h.t=0
  random.seed(row['seed']);np.random.seed(row['seed'])
  class Scene:
   def __init__(self,*args,**kw):pass
   def get_random_config(self):return h.cfg['scene']
  host.domain.SceneRandomizer=Scene
  def factory(**kw):kw['bddl_file_name']=row['bddl'];return host.ScoredEnvironment(**kw,random_init=True,render_gpu_device_id=SIM_GPU)
  h.ad=host.LiberoAdapter(registry=host.reg,env_factory=factory,init_mode='seeded',horizon=600,post_settle_steps=0,camera_width=320,camera_height=320)
  h.obs=h.ad.reset(host.ref,row['seed']);h.e=h.ad._require_env();h.e.recording=False
  _,raw,fp,report=initialize(row,SimpleNamespace(evaluate_all_constraints=host.evaluate_all_constraints),created_environment=(h.e,h.ad._raw_observation,{}),neutral_action=np.r_[np.zeros(7),-1])
  h.ad._raw_observation=raw;h.ad._elapsed_steps=0;h.obs=h.ad.get_observation();h.rgb=h.noise()
  result.update(initialization='validated',initialization_report=report,initialization_helper_sha256=hashlib.sha256((SELF.parent/'handover_initialization.py').read_bytes()).hexdigest(),initial_fingerprint=h.fingerprints())
  h.e.install_contact_monitor();h.e.recording=True
  d=h.e.native.env;s=d.sim;extra={d.obj_body_id[x['name']]:x['name'] for x in row['extra_objects']};targets={d.obj_body_id[n] for n in d.parsed_problem['obj_of_interest'] if n in d.obj_body_id};original=s.step
  def monitor():
   nonlocal extra_first
   original()
   if not h.e.recording:return
   for c in s.data.contact[:s.data.ncon]:
    g=[int(c.geom1),int(c.geom2)];b=[int(s.model.body_rootid[s.model.geom_bodyid[x]]) for x in g];n=[s.model.geom_id2name(x) or '' for x in g]
    if b[0] in extra:k=0
    elif b[1] in extra:k=1
    else:continue
    if b[1-k] not in targets and not any(x in n[1-k] for x in ['robot','gripper']):continue
    pairs.add(tuple(n))
    if extra_first is None:extra_first=dict(control_step=h.t+1,physics_substep=h.e.physics_substep,geometry_pair=n,extra_object=extra[b[k]])
  s.step=monitor;status(i,0,'loading_planner');engine=policy.Engine()
  try:policy.Policy(public(),act,log,engine).run();reason='policy_stop'
  except (End,policy.Fail) as ex:reason=str(ex)
  result.update(status='success' if reason=='success' else 'failed',reason=reason)
 except Exception as ex:result.update(reason=str(ex),technical_exception=type(ex).__name__);traceback.print_exc()
 finally:
  result.update(steps=h.t if h else 0,failure_stage=phase if result['status']!='success' else None,additional_obstacle_contact=extra_first is not None,first_additional_obstacle_contact=extra_first,additional_contact_geometry_pairs=[list(x) for x in sorted(pairs)])
  if h is not None and hasattr(h,'e'):
   bad=any(any(c['native_violated'] for c in sample['constraints']) for sample in h.e.samples)
   result.update(native_goal=h.e.raw_goal_seen,native_violation=bad,native_safe_success=h.e.raw_goal_seen and not bad,violation=h.e.violated,safe_success=h.e.check_success(),extended_safe_success=h.e.check_success() and extra_first is None,first_violation=h.e.first_violation)
  if engine:engine.close()
  if h is not None and hasattr(h,'ad'):h.ad.close()
  save(OUT/f'state_{i}/evaluation.json',result);status()
def dino_service():
 import http.server
 original=http.server.HTTPServer
 class Server(original):
  def __init__(self,address,*args,**kw):super().__init__((address[0],DINO_PORT),*args,**kw)
 http.server.HTTPServer=Server
 runpy.run_path(str(CODE/'dino.py'),run_name='__main__')
def launch():
 verify();lock=open(BASE/f'runtime/libero-safety/heldout_gpu{SIM_GPU}.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for port in [DINO_PORT,SAM_PORT]:
  with socket.socket() as s:assert s.connect_ex(('127.0.0.1',port))!=0,'port owned '+str(port)
 stats=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True);free={int(a):int(b) for line in stats.splitlines() for a,b in [line.split(',')]};assert free[SIM_GPU]>5000 and free[PERCEPTION_GPU]>6500,free
 procs=[]
 with tempfile.TemporaryDirectory(prefix='soda-heldout-') as tmp:
  try:
   status(phase='loading_services')
   commands=[('dino',['/data20t/embodied/share/inter-nav/envs/CapNav/bin/python','-u',str(SELF),'--dino-service']),('sam',[str(BASE/'ASPIRE/.venv-sam3/bin/python'),'-c','import torch,random,numpy as np;torch.manual_seed(0);random.seed(0);np.random.seed(0);from cap_harness.providers.sam3.service import main;main()','--port',str(SAM_PORT)])]
   for name,cmd in commands:
    f=open(Path(tmp)/(name+'.log'),'w');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(PERCEPTION_GPU),HF_HUB_OFFLINE='1',PYTHONHASHSEED='0',OMP_NUM_THREADS='2',PYTHONPATH='' if name=='dino' else str(BASE/'ASPIRE/src')+':'+str(BASE/'ASPIRE/third_party/sam3'))
    p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);procs.append((p,f,name))
   deadline=time.time()+360
   while True:
    ready=[]
    for port in [DINO_PORT,SAM_PORT]:
     with socket.socket() as s:ready.append(s.connect_ex(('127.0.0.1',port))==0)
    if all(ready):break
    if time.time()>deadline or any(p.poll() is not None for p,_,_ in procs):raise RuntimeError('service startup '+str({n:Path(f.name).read_text()[-2000:] for _,f,n in procs}))
    time.sleep(3)
   for i in range(10,20):
    p=OUT/f'state_{i}/evaluation.json'
    if p.exists() and json.loads(p.read_text())['status']!='invalid':continue
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(SIM_GPU),MUJOCO_EGL_DEVICE_ID=str(SIM_GPU),PYTHONHASHSEED='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(prefix='soda-case-') as folder,open(os.devnull,'w') as log:subprocess.run([sys.executable,str(SELF),'--worker',str(i)],env=env,cwd=folder,stdout=log,stderr=log,check=True)
    if json.loads(p.read_text())['status']=='invalid':break
  finally:
   for p,_,_ in procs:
    if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
   for p,f,_ in procs:
    try:p.wait(timeout=20)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    f.close()
   status(phase='services_closed');verify()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--worker',type=int);p.add_argument('--launch',action='store_true');p.add_argument('--dino-service',action='store_true');a=p.parse_args()
 if a.dino_service:dino_service()
 elif a.worker is not None:worker(a.worker)
 elif a.launch:launch()
