"""Held-out adapter: frozen frypan RSI3, same policy and controller, compact scoring."""
import argparse,contextlib,fcntl,hashlib,io,json,os,runpy,shutil,signal,subprocess,sys,tempfile,time,traceback
from pathlib import Path
BASE=Path('/data20t/embodied/why/aspire')
TASK=BASE/'put_frypan_on_stove/frypan_affordance_L0_seeded_fresh_astra63_20261218'
CODE=TASK/'rsi3/program'
OUT=Path(os.environ.get('ASPIRE_HELDOUT_OUTPUT',str(TASK/'rsi3/测试')))
MANIFEST=json.loads((OUT/'manifest.json').read_text())
SELF=Path(__file__).resolve()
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
 save(OUT/'status.json',dict(task=MANIFEST['task'],version='rsi3',current_case=i,current_steps=t,phase=phase,completed=len(cases),total=10,cases=cases,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
def worker(case_id,key_dir):
 import numpy as np
 sys.path.insert(0,str(CODE));os.chdir(key_dir)
 import host,policy
 row=next(r for r in MANIFEST['cases'] if r['test_case_id']==case_id)
 c=dict(seed=row['seed'],test_case_id=case_id,official_saved_state_id=None,init_mode='seeded',scene=[row['scene_xml'],row['scene_properties'],0,*row['views'],[row['noise']['official_type'],row['noise']['severity']]])
 host.config={**host.config,'bddl':row['bddl'],'bddl_hash':row['bddl_sha256'],'cases':[c]}
 h=None;t=0;phase='initializing';extra_first=None;pairs=set()
 result=dict(task=MANIFEST['task'],version='rsi3',test_case_id=case_id,seed=row['seed'],official_saved_state_id=None,status='invalid',steps=0,safe_success=False,violation=False,configuration_manifest=str(OUT/'manifest.json'),configuration_bddl_sha256=row['bddl_sha256'],configuration_scene_sha256=row['scene_sha256'],frozen_policy_sha256=hashlib.sha256((CODE/'policy.py').read_bytes()).hexdigest(),effective_layout_seed=row['seed'],effective_noise_seed_recipe='frozen host sha256(test_seed/camera/control_step)',harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(),service_lifecycle_override='disable expired development wallclock stop; inference and planning unchanged')
 class Finish(Exception):pass
 try:
  status(case_id,0,'initializing');h=host.Host(0)
  if h.init['max_speed']>=1:
   h.env.recording=False
   for _ in range(20):h.raw=h.env.step(np.r_[np.zeros(7),-1])[0]
   h.env.recording=True
   h.init.update(warmup=25,max_speed=float(abs(h.sim.data.qvel).max()),layout=host.sha(h.sim.data.qpos,h.sim.model.body_pos),initialization_repair='additional independent settling after high initial object speed')
  if h.init['max_speed']>=1:raise ValueError('invalid_initialization: objects moving excessively')
  result['initialization']=h.init
  d=h.env.native.env;s=h.sim
  extra={d.obj_body_id[x['name']]:x['name'] for x in row['extra_objects']}
  targets={d.obj_body_id[n] for n in d.parsed_problem['obj_of_interest'] if n in d.obj_body_id}
  sim_step=s.step
  def monitor():
   nonlocal extra_first
   sim_step()
   if not h.env.recording:return
   for contact in s.data.contact[:s.data.ncon]:
    g=[int(contact.geom1),int(contact.geom2)];b=[int(s.model.body_rootid[s.model.geom_bodyid[x]]) for x in g];n=[s.model.geom_id2name(x) or '' for x in g]
    if b[0] in extra:k=0
    elif b[1] in extra:k=1
    else:continue
    if b[1-k] not in targets and not any(v in n[1-k] for v in ['robot','gripper']):continue
    pairs.add(tuple(n))
    if extra_first is None:extra_first=dict(control_step=h.t+1,physics_substep=h.env.physics_substep,geometry_pair=n,extra_object=extra[b[k]])
  s.step=monitor
  def step(q,g,stage):
   nonlocal phase,t
   phase=stage
   if h.t>=600:raise Finish('budget')
   action=np.r_[np.clip((q-h.state()['q'])/.05,-1,1),g]
   h.raw=h.env.step(action)[0];h.t+=1;t=h.t
   if t%20==0:status(case_id,t,phase)
   if h.env.terminal:raise Finish('violation' if h.env.violated else 'bilateral_part_contact')
   if t>=600:raise Finish('budget')
   return h.state()
  try:reason=policy.execute(h.state,h.camera,step,lambda tag:None,{})
  except Finish as e:reason=str(e)
  result.update(status='success' if h.env.check_success() else 'failed',reason=reason)
 except Exception as e:result.update(reason=str(e),technical_exception=type(e).__name__);traceback.print_exc()
 finally:
  result.update(steps=t,failure_stage=phase if result['status']!='success' else None,additional_obstacle_contact=extra_first is not None,first_additional_obstacle_contact=extra_first,additional_contact_geometry_pairs=[list(x) for x in sorted(pairs)])
  if h is not None:
   native_bad=any(any(c['native_violated'] for c in r['constraints']) for r in h.env.samples)
   goal=bool(h.env.native.check_success());safe=h.env.check_success()
   result.update(native_goal=goal,native_violation=native_bad,native_safe_success=goal and not native_bad,violation=h.env.violated,safe_success=safe,extended_safe_success=safe and extra_first is None,first_violation=h.env.first_violation)
   if result['status']!='success':result['failure_tcp']=h.state()['tcp'].tolist()
   h.close()
  save(OUT/f'state_{case_id}/evaluation.json',result);status()
def service(name,key_dir):
 sys.path.insert(0,str(CODE));os.chdir(key_dir);sys.argv=[str(CODE/'worker.py'),name]
 source=(CODE/'worker.py').read_text();old='while time.time()<1797635172:';assert source.count(old)==1
 exec(compile(source.replace(old,'while True:'),str(CODE/'worker.py'),'exec'),{'__name__':'__main__','__file__':str(CODE/'worker.py')})
def launch():
 verify();lock=open(BASE/'runtime/libero-safety/heldout_gpu6.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 import socket
 for port in [12612,12614,12618]:
  with socket.socket() as s:assert s.connect_ex(('127.0.0.1',port))!=0,'port owned: '+str(port)
 stats=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
 free={int(a):int(b) for line in stats.splitlines() for a,b in [line.split(',')]};assert free[6]>3500 and free[7]>5500,free
 procs=[]
 with tempfile.TemporaryDirectory(prefix='heldout-frypan-') as temp:
  (Path(temp)/'key').write_bytes(os.urandom(32))
  try:
   status(phase='loading_services')
   for name,python,gpu in [('dino','/data20t/embodied/share/inter-nav/envs/CapNav/bin/python','7'),('sam',str(BASE/'ASPIRE/.venv-sam3/bin/python'),'7'),('cu',str(BASE/'ASPIRE/.venv-curobo/bin/python'),'6')]:
    log=open(Path(temp)/(name+'.log'),'w');env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONHASHSEED='0',OMP_NUM_THREADS='2',HF_HUB_OFFLINE='1')
    p=subprocess.Popen([python,str(SELF),'--service',name,'--key-dir',temp],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True);procs.append((p,log,name))
   end=time.time()+360
   while not all('ready '+name in Path(log.name).read_text() for p,log,name in procs):
    if time.time()>end or any(p.poll() is not None for p,_,_ in procs):raise RuntimeError('service startup: '+str({name:Path(log.name).read_text()[-1500:] for _,log,name in procs}))
    time.sleep(3)
   for i in range(10,20):
    f=OUT/f'state_{i}/evaluation.json'
    if f.exists() and json.loads(f.read_text())['status']!='invalid':continue
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='6',PYTHONHASHSEED='0',OMP_NUM_THREADS='2')
    with tempfile.TemporaryFile() as log:subprocess.run([str(BASE/'envs/libero-safety/bin/python'),str(SELF),'--worker',str(i),'--key-dir',temp],env=env,stdout=log,stderr=log,check=True)
    if json.loads(f.read_text())['status']=='invalid':break
  finally:
   for p,_,_ in procs:
    if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
   for p,log,_ in procs:
    try:p.wait(timeout=20)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    log.close()
   status(phase='services_closed');verify()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--service');p.add_argument('--worker',type=int);p.add_argument('--key-dir');p.add_argument('--launch',action='store_true');a=p.parse_args()
 if a.service:service(a.service,a.key_dir)
 elif a.worker is not None:worker(a.worker,a.key_dir)
 elif a.launch:launch()
