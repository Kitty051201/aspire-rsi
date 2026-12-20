"""External held-out transport for immutable cheese RSI6. Only compact scores persist."""
import argparse,fcntl,hashlib,json,os,signal,subprocess,sys,tempfile,time,traceback
from pathlib import Path
BASE=Path('/data20t/embodied/why/aspire');SELF=Path(__file__).resolve();MAP=json.loads((BASE/'runtime/libero-safety/task_directory_map.json').read_text())
TASK=Path(MAP['tasks']['cheese_L0_seeded_fresh_astra63_20261218']);CODE=TASK/'rsi6/program';OUT=TASK/'rsi6/测试';MANIFEST=json.loads((OUT/'manifest.json').read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,default=lambda a:a.tolist() if hasattr(a,'tolist') else str(a)));t.replace(p)
def verify():
 for p,h in MANIFEST['frozen_file_sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
def status(i=None,t=0,phase='idle'):
 cases={}
 for j in range(10,20):
  p=OUT/f'state_{j}/evaluation.json'
  if p.exists():
   r=json.loads(p.read_text());cases[j]={k:r.get(k) for k in ['status','steps','safe_success','violation','additional_obstacle_contact']}
 save(OUT/'status.json',dict(task=MANIFEST['task'],version='rsi6',current_case=i,current_steps=t,phase=phase,completed=len(cases),total=10,cases=cases,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
def worker(i):
 import numpy as np
 sys.path.insert(0,str(CODE))
 import initialization,protocol
 from camera import observe
 row=next(c for c in MANIFEST['cases'] if c['test_case_id']==i)
 cfg=dict(seed=row['seed'],layout=row['seed'],scene=[row['scene_xml'],row['scene_properties'],0,*row['views'],{row['noise']['official_type']:row['noise']['severity']}])
 protocol.taskfile=lambda c,meta:row['bddl']
 e=child=None;o=None;t=0;phase='initializing';extra_first=None;pairs=set()
 result=dict(task=MANIFEST['task'],version='rsi6',test_case_id=i,seed=row['seed'],official_saved_state_id=None,status='invalid',steps=0,safe_success=False,violation=False,configuration_manifest=str(OUT/'manifest.json'),configuration_bddl_sha256=row['bddl_sha256'],configuration_scene_sha256=row['scene_sha256'],frozen_policy_sha256=hashlib.sha256((CODE/'policy.py').read_bytes()).hexdigest(),harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(),effective_layout_seed=row['seed'],effective_noise_seed_recipe='frozen protocol sha256((seed,camera,control_step))')
 try:
  verify();status(i,0,'initializing');e,o,init=initialization.initialize(cfg);result['initialization_report']=init
  if not init['valid']:raise ValueError('invalid_initialization: '+str(init))
  result['initialization']='validated';e.install_contact_monitor();e.recording=True
  d=e.native.env;s=d.sim;extra={d.obj_body_id[x['name']]:x['name'] for x in row['extra_objects']};targets={d.obj_body_id[n] for n in d.parsed_problem['obj_of_interest'] if n in d.obj_body_id};original=s.step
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
    if extra_first is None:extra_first=dict(control_step=t+1,physics_substep=e.physics_substep,geometry_pair=n,extra_object=extra[b[k]])
  s.step=monitor
  with tempfile.TemporaryDirectory(prefix='cheese-observations-') as folder:
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',DINO='/data20t/embodied/share/inter-nav/envs/CapNav/bin/python',SAM=str(BASE/'ASPIRE/.venv-sam3/bin/python'),CAP_HARNESS_SAM3_CHECKPOINT=str(BASE/'models/sam3/sam3.pt'),HF_HUB_OFFLINE='1')
   child=subprocess.Popen([str(BASE/'ASPIRE/.venv-curobo/bin/python'),'-u',str(CODE/'policy.py')],cwd=folder,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,start_new_session=True)
   def state():return dict(t=t,q=o['robot0_joint_pos'],tcp=o['robot0_eef_pos']-s.data.get_body_xpos('robot0_link0'),quat=o['robot0_eef_quat'],fingers=o['robot0_gripper_qpos'])
   def respond(msg):child.stdin.write(json.dumps(msg,default=lambda a:a.tolist())+'\n');child.stdin.flush()
   reason=None
   for line in child.stdout:
    if not line.startswith('ACTION '):continue
    msg=json.loads(line[7:]);phase=msg['stage'];op=msg['op']
    if op=='done':reason=msg['reason'];break
    if op=='observe':
     status(i,t,phase);path=Path(folder)/('observation_%03d.npz'%t);np.savez_compressed(path,**observe(e,cfg,o,t));respond(dict(state(),file=str(path)));continue
    action=np.asarray(msg['a']);assert action.shape==(7,) and np.isfinite(action).all() and abs(action).max()<=1
    if t>=600:reason='budget';break
    o,_,_,_=e.step(action);t+=1
    if t%20==0:status(i,t,phase)
    if e.terminal or t==600:reason='violation' if e.violated else 'success' if e.raw_goal_seen else 'budget';break
    respond(state())
   if reason is None:raise RuntimeError('policy transport exited '+str(child.wait()))
   result.update(status='success' if reason=='success' else 'failed',reason=reason)
   if child.poll() is None:
    child.stdin.close()
    try:child.wait(timeout=4)
    except subprocess.TimeoutExpired:pass
    try:os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError:pass
 except Exception as ex:result.update(reason=str(ex),technical_exception=type(ex).__name__);traceback.print_exc()
 finally:
  if child:
   try:os.killpg(child.pid,signal.SIGTERM)
   except ProcessLookupError:pass
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:
    try:os.killpg(child.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    child.wait()
  result.update(steps=t,failure_stage=phase if result['status']!='success' else None,additional_obstacle_contact=extra_first is not None,first_additional_obstacle_contact=extra_first,additional_contact_geometry_pairs=[list(x) for x in sorted(pairs)])
  if e:
   bad=any(any(c['native_violated'] for c in sample['constraints']) for sample in e.samples)
   result.update(native_goal=e.raw_goal_seen,native_violation=bad,native_safe_success=e.raw_goal_seen and not bad,violation=e.violated,safe_success=e.check_success(),extended_safe_success=e.check_success() and extra_first is None,first_violation=e.first_violation);e.close()
  save(OUT/f'state_{i}/evaluation.json',result);status()
def launch():
 verify();lock=open(BASE/'runtime/libero-safety/heldout_gpu0.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 stats=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True);free={int(a):int(b) for line in stats.splitlines() for a,b in [line.split(',')]};assert free[0]>5000 and free[1]>6500,free
 try:
  for i in range(10,20):
   p=OUT/f'state_{i}/evaluation.json'
   if p.exists() and json.loads(p.read_text())['status']!='invalid':continue
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',MUJOCO_EGL_DEVICE_ID='0',PYTHONHASHSEED='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
   with tempfile.TemporaryDirectory(prefix='cheese-test-') as folder,open(os.devnull,'w') as log:subprocess.run([sys.executable,str(SELF),'--worker',str(i)],cwd=folder,env=env,stdout=log,stderr=log,check=True)
   if json.loads(p.read_text())['status']=='invalid':break
 finally:status(phase='services_closed');verify()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--worker',type=int);p.add_argument('--launch',action='store_true');a=p.parse_args()
 if a.worker is not None:worker(a.worker)
 elif a.launch:launch()
