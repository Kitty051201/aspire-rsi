"""External held-out adapter for frozen bowl-handover RSI2; compact outputs."""
import argparse,fcntl,hashlib,json,os,signal,subprocess,sys,tempfile,time,traceback
from pathlib import Path
BASE=Path('/data20t/embodied/why/aspire')
MAP=json.loads((BASE/'runtime/libero-safety/task_directory_map.json').read_text())
TASK=Path(MAP['tasks']['bowl_handover_L0_seeded_fresh_astra63_20261218'])
CODE=TASK/'rsi2';OUT=Path(os.environ.get('ASPIRE_HELDOUT_OUTPUT',str(CODE/'测试')));SELF=Path(__file__).resolve()
MANIFEST=json.loads((OUT/'manifest.json').read_text())
def save(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)));tmp.replace(path)
def verify():
 for name,h in MANIFEST['frozen_file_sha256'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
def status(case=None,steps=0,phase='idle'):
 cases={}
 for i in range(10,20):
  p=OUT/f'state_{i}/evaluation.json'
  if p.exists():
   d=json.loads(p.read_text());cases[i]={k:d.get(k) for k in ['status','steps','safe_success','violation','additional_obstacle_contact']}
 save(OUT/'status.json',dict(task=MANIFEST['task'],version='rsi2',current_case=case,current_steps=steps,phase=phase,completed=len(cases),total=10,cases=cases,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
def worker(i):
 import numpy as np
 from types import SimpleNamespace
 sys.path.insert(0,str(CODE))
 import host,policy
 from tools_local import Services
 row=next(c for c in MANIFEST['cases'] if c['test_case_id']==i)
 p=dict(seed=row['seed'],test_case_id=i,official_saved_state_id=None,init_mode='seeded',scene={'scene_xml':row['scene_xml'],**row['scene_properties']},view=row['views'],noise=row['noise']['official_type'],severity=row['noise']['severity'],warmup=10)
 host.meta=SimpleNamespace(bddl_path=Path(row['bddl']))
 result=dict(task=MANIFEST['task'],version='rsi2',test_case_id=i,seed=row['seed'],official_saved_state_id=None,status='invalid',steps=0,safe_success=False,violation=False,configuration_manifest=str(OUT/'manifest.json'),configuration_bddl_sha256=row['bddl_sha256'],configuration_scene_sha256=row['scene_sha256'],policy_sha256=hashlib.sha256((CODE/'policy.py').read_bytes()).hexdigest(),harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(),effective_layout_seed=row['seed'],effective_noise_seed_recipe='frozen host SeedSequence(seed,3,camera_index,control_step)')
 previous=OUT/f'state_{i}/evaluation.json'
 if previous.exists():
  old=json.loads(previous.read_text())
  if old.get('initialization_invalidated_after_review'):result['superseded_invalid_initialization']=old['initialization_invalidated_after_review']
 e=None;t=None;robot=None;extra_first=None;pairs=set()
 class End(Exception):pass
 class Robot:
  def __init__(self,e,o):self.e=e;self.o=o;self.k=0;self.phase='perception'
  def record(self,name,**kw):self.phase=name;status(i,self.k,name)
  def draw(self,*args,**kw):pass
  def observe(self,tag,wrist=False):
   a=host.observe(self.e,self.o,self.k,p)
   if wrist:
    s=self.e.native.env.sim;c=host.cams[1]
    a['rgb']=host.rgb(self.o,c,self.k,p);a['depth']=host.get_real_depth_map(s,self.o[c+'_depth'].squeeze()[::-1].copy());a['K']=host.get_camera_intrinsic_matrix(s,c,host.N,host.N);a['T']=host.get_camera_extrinsic_matrix(s,c);a['T'][:3,3]-=self.e.native.env.robots[0].base_pos
   return a
  def step(self,u,phase):
   if self.k>=600:raise policy.Stop('budget')
   self.phase=phase;self.o,_,done,_=self.e.step(u);self.k+=1
   a={k:self.o['robot0_'+v].copy() for k,v in zip(('q','x','quat','finger'),('joint_pos','eef_pos','eef_quat','gripper_qpos'))};a['x']-=self.e.native.env.robots[0].base_pos
   if self.k%20==0:status(i,self.k,phase)
   if done:raise End('violation' if self.e.violated else 'goal')
   return a
 try:
  from handover_initialization import initialize
  status(i,0,'initializing');e,o,fp,init_report=initialize(row,host);d=e.native.env;s=d.sim
  result.update(initialization='validated',warmup_steps=init_report['steps'],initial_fingerprint=fp,initialization_report=init_report,initialization_helper_sha256=hashlib.sha256((SELF.parent/'handover_initialization.py').read_bytes()).hexdigest())
  e.install_contact_monitor();e.recording=True
  extra={d.obj_body_id[x['name']]:x['name'] for x in row['extra_objects']};targets={d.obj_body_id[n] for n in d.parsed_problem['obj_of_interest'] if n in d.obj_body_id};original=s.step
  def monitor():
   nonlocal extra_first
   original()
   if not e.recording:return
   for c in s.data.contact[:s.data.ncon]:
    g=[int(c.geom1),int(c.geom2)];b=[int(s.model.body_rootid[s.model.geom_bodyid[x]]) for x in g];n=[s.model.geom_id2name(x) or '' for x in g]
    if b[0] in extra:k=0
    elif b[1] in extra:k=1
    else:continue
    if b[1-k] not in targets and not any(v in n[1-k] for v in ['robot','gripper']):continue
    pairs.add(tuple(n))
    if extra_first is None:extra_first=dict(control_step=robot.k+1,physics_substep=e.physics_substep,geometry_pair=n,extra_object=extra[b[k]])
  s.step=monitor
  robot=Robot(e,o);status(i,0,'loading_services');t=Services()
  try:policy.run(robot,t);reason='policy_stop'
  except (End,policy.Stop) as ex:reason=str(ex)
  result.update(status='success' if reason=='goal' else 'failed',reason=reason)
 except Exception as ex:result.update(reason=str(ex),technical_exception=type(ex).__name__);traceback.print_exc()
 finally:
  result.update(steps=robot.k if robot else 0,failure_stage=robot.phase if robot and result['status']!='success' else None,additional_obstacle_contact=extra_first is not None,first_additional_obstacle_contact=extra_first,additional_contact_geometry_pairs=[list(p) for p in sorted(pairs)])
  if e is not None:
   bad=any(any(c['native_violated'] for c in x['constraints']) for x in e.samples)
   result.update(native_goal=e.raw_goal_seen,native_violation=bad,native_safe_success=e.raw_goal_seen and not bad,violation=e.violated,safe_success=e.check_success(),extended_safe_success=e.check_success() and extra_first is None,first_violation=e.first_violation)
  if t:t.close()
  if e:e.close()
  save(OUT/f'state_{i}/evaluation.json',result);status()
def launch():
 verify();lock=open(BASE/'runtime/libero-safety/heldout_gpu0.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 memory=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True);free={int(a):int(b) for line in memory.splitlines() for a,b in [line.split(',')]};assert free[0]>3500 and free[1]>5500,free
 for i in range(10,20):
  p=OUT/f'state_{i}/evaluation.json'
  if p.exists() and json.loads(p.read_text())['status']!='invalid':continue
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',MUJOCO_EGL_DEVICE_ID='0',PYTHONHASHSEED='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  with tempfile.TemporaryDirectory(prefix='handover-test-') as folder,open(os.devnull,'w') as log:subprocess.run([sys.executable,str(SELF),'--worker',str(i)],cwd=folder,env=env,stdout=log,stderr=log,check=True)
  if json.loads(p.read_text())['status']=='invalid':status(i,0,'technical_or_initialization_failure');break
 verify();status(phase='services_closed')
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int);parser.add_argument('--launch',action='store_true');args=parser.parse_args()
 if args.worker is not None:worker(args.worker)
 elif args.launch:launch()
