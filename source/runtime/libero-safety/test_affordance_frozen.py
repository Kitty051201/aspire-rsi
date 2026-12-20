"""Frozen lemon/hammer held-out adapters; transport-only changes, compact scoring."""
import argparse,copy,fcntl,hashlib,json,os,runpy,signal,socket,subprocess,sys,tempfile,time,traceback
from pathlib import Path
B=Path('/data20t/embodied/why/aspire');RT=B/'runtime/libero-safety';SELF=Path(__file__).resolve();MAP=json.loads((RT/'task_directory_map.json').read_text())
S={'lemon':('lemon_affordance_L0_seeded_fresh_astra63_20261218','rsi1','code',12600),'hammer':('hammer_affordance_L0_seeded_fresh_astra63_20261218','rsi10','',12800)}
def paths(k):
 t,v,sub,ports=S[k];root=Path(MAP['tasks'][t]);return t,root/v/sub,root/v/os.environ.get('ASPIRE_HELDOUT_OUTPUT_NAME','\u6d4b\u8bd5'),int(os.environ.get('ASPIRE_TABLETOP_SIM_GPU',4)),int(os.environ.get('ASPIRE_TABLETOP_PERCEPTION_GPU',5)),ports
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,default=lambda a:a.tolist() if hasattr(a,'tolist') else str(a)));tmp.replace(p)
def verify(k):
 _,_,out,*_=paths(k);m=json.loads((out/'manifest.json').read_text())
 for p,h in m['frozen_file_sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
 return m
def status(k,i=None,t=0,phase='idle'):
 task,_,out,*_=paths(k);cases={}
 for n in range(10,20):
  p=out/f'state_{n}/evaluation.json'
  if p.exists():
   x=json.loads(p.read_text());cases[n]={a:x.get(a) for a in ['status','steps','safe_success','violation']}
 save(out/'status.json',dict(task=task,current_case=i,current_steps=t,phase=phase,completed=len(cases),total=10,cases=cases,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
def service(k,name):
 _,code,_,_,_,base=paths(k);sys.path.insert(0,str(code));import http.server
 original=http.server.HTTPServer
 class Server(original):
  def __init__(self,address,*a,**kw):super().__init__((address[0],base+{'dino':12,'sam':14,'plan':18}[name]),*a,**kw)
 http.server.HTTPServer=Server
 if k=='hammer':sys.argv=[str(code/'server.py'),name];runpy.run_path(str(code/'server.py'),run_name='__main__')
 elif name=='dino':runpy.run_path(str(code/'detector.py'),run_name='__main__')
 elif name=='plan':sys.argv=[str(code/'planner.py'),'--port',str(base+18)];runpy.run_path(str(code/'planner.py'),run_name='__main__')
 else:
  from cap_harness.providers.sam3.service import main
  sys.argv=['sam3','--port',str(base+14),'--checkpoint',str(B/'models/sam3/sam3.pt')];main()
def worker(k,i,folder):
 import numpy as np
 task,code,out,gpu,_,base=paths(k);manifest=verify(k);row=next(r for r in manifest['cases'] if r['test_case_id']==i);sys.path.insert(0,str(code));os.chdir(folder)
 import host,policy
 h=e=None;t=0;phase='initializing';original_score=host.ScoredEnvironment
 class Scored(original_score):
  def __init__(self,**kw):kw.update(bddl_file_name=row['bddl'],render_gpu_device_id=gpu);super().__init__(**kw)
 host.ScoredEnvironment=Scored
 result=dict(task=task,version=S[k][1],test_case_id=i,seed=row['seed'],official_saved_state_id=None,status='invalid',steps=0,safe_success=False,violation=False,additional_obstacle_contact=False,extra_object_count=0,configuration_manifest=str(out/'manifest.json'),configuration_bddl_sha256=row['bddl_sha256'],configuration_scene_sha256=row['scene_sha256'],policy_sha256=hashlib.sha256((code/'policy.py').read_bytes()).hexdigest(),harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest())
 class End(Exception):pass
 try:
  status(k,i,0,'initializing');root=code.parent.parent if k=='lemon' else code.parent
  if k=='lemon':
   cfg=copy.deepcopy(json.loads((root/'cases.json').read_text())[0]);cfg.update(seed=row['seed'],official_saved_state_id=None,scene=[row['scene_xml'],row['scene_properties']],camera=row['views'],noise={row['noise']['official_type']:row['noise']['severity']},noise_seed=host.stream(row['seed'],'agentview'))
   Path('cases.json').write_text(json.dumps([cfg]));h,cfg=host.init(0);e=h._env
   if not cfg['stable'] or not all(cfg['initial_support'].values()) or e.native.check_success():raise ValueError('invalid lemon initialization')
   result.update(initialization='validated',initialization_report={a:cfg.get(a) for a in ['initial_support','stable','repairs','fingerprints']},effective_layout_seed=row['seed'],effective_noise_seed=cfg['noise_seed'])
   a=host.packet(h);np.savez_compressed('input.npz',**a);env=dict(os.environ,PYTHONPATH=str(B/'ASPIRE/src'),CUDA_VISIBLE_DEVICES=str(gpu))
   status(k,i,0,'depth_filtering')
   mapped=subprocess.run([str(B/'ASPIRE/.venv-curobo/bin/python'),str(code/'mapping.py'),'input.npz','filtered.npz'],env=env,capture_output=True,timeout=160)
   if mapped.returncode:raise RuntimeError('depth mapping '+mapped.stderr.decode(errors='replace')[-1800:])
   filtered=np.load('filtered.npz');oldpost=policy.requests.post
   def post(url,*a,**kw):
    for p,q in [(12612,base+12),(12614,base+14),(12618,base+18)]:url=url.replace(':'+str(p)+'/',':'+str(q)+'/')
    return oldpost(url,*a,**kw)
   policy.requests.post=post;report={};g=policy.policy(a,filtered,report,lambda *a:None);answer=None
   while True:
    try:phase,u=g.send(answer)
    except StopIteration as ex:reason=ex.value;break
    if t>=600:reason='budget';break
    h._raw_observation,_,done,_=e.step(u);t+=1;raw=h._raw_observation;answer=dict(q=raw['robot0_joint_pos'].copy(),grip=raw['robot0_gripper_qpos'].copy())
    if t%20==0:status(k,i,t,phase)
    if done:reason='goal' if e.check_success() else 'violation';break
   result['failure_context']=report.get('phases',[])[-1:]
  else:
   cfg=copy.deepcopy(json.loads((code/'config.json').read_text())[0]);cfg.update(seed=row['seed'],official_saved_state_id=None,scene=[row['scene_xml'],row['scene_properties'],0,*row['views'],{row['noise']['official_type']:row['noise']['severity']}]);cfg['streams']={key:host.stream(row['seed'],key) for key in cfg['streams']};cfg['streams']['layout']=row['seed']
   import api
   oldrpc=api.rpc
   def rpc(port,**kw):return oldrpc({12412:base+12,12414:base+14,12418:base+18}.get(port,port),**kw)
   api.rpc=rpc;policy.rpc=rpc;h=host.Host(cfg);o=h.start();e=h.native_env
   extra_warmup=0
   if np.max(abs(e.sim.data.qvel[9:]))>=2:
    e.recording=False
    for extra_warmup in range(1,61):
     raw,_,_,_=e.step(np.r_[np.zeros(7),-1]);h._raw_observation=raw
     if extra_warmup>=20 and np.max(abs(e.sim.data.qvel[9:]))<.08:break
    h._elapsed_steps=0;o=h.get_observation();e.recording=True
    h.init.update(additional_initialization_steps=extra_warmup,initialization_repair='passive settling of high-speed initial objects')
   if e.native.check_success() or np.max(abs(e.sim.data.qvel[9:]))>=2:raise ValueError('invalid hammer initialization; goal='+str(e.native.check_success())+' max_velocity='+str(float(np.max(abs(e.sim.data.qvel[9:])))))
   result.update(initialization='validated',initialization_report=h.init,effective_layout_seed=cfg['streams']['layout'],effective_noise_seed=cfg['streams']['noise'])
   def step(action,stage):
    nonlocal t,phase,o
    phase=stage
    if t>=600:raise End('budget')
    raw,_,done,_=e.step(action);t+=1;h._elapsed_steps=t;h._raw_observation=raw;o=h.get_observation()
    if t%20==0:status(k,i,t,phase)
    if done:raise End('goal' if e.check_success() else 'violation')
    if t==600:raise End('budget')
    return o
   context=[]
   try:reason=policy.execute(o,step,lambda stage,row,data:context.append(dict(stage=stage,**row)))
   except End as ex:reason=str(ex)
   result['failure_context']=context[-1:]
  result.update(status='success' if e.check_success() else 'failed',reason=reason)
 except Exception as ex:result.update(reason=str(ex),technical_exception=type(ex).__name__);traceback.print_exc()
 finally:
  result.update(steps=t,failure_stage=phase if result['status']!='success' else None)
  if e and result['status']!='invalid':
   bad=any(any(c['native_violated'] for c in s['constraints']) for s in e.samples);result.update(native_goal=e.raw_goal_seen,native_violation=bad,native_safe_success=e.raw_goal_seen and not bad,violation=e.violated,safe_success=e.check_success(),extended_safe_success=e.check_success(),first_violation=e.first_violation)
  if h:h.close()
  save(out/f'state_{i}/evaluation.json',result);status(k)
def launch(k):
 _,code,out,gpu,perception,base=paths(k);verify(k);lock=open(RT/f'heldout_gpu{gpu}.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for port in [base+12,base+14,base+18]:
  with socket.socket() as s:assert s.connect_ex(('127.0.0.1',port))!=0,'port owned '+str(port)
 procs=[]
 with tempfile.TemporaryDirectory(prefix=k+'-services-') as folder:
  try:
   status(k,phase='loading_services')
   for name,python in [('dino','/data20t/embodied/share/inter-nav/envs/CapNav/bin/python'),('sam',str(B/'ASPIRE/.venv-sam3/bin/python')),('plan',str(B/'ASPIRE/.venv-curobo/bin/python'))]:
    log=open(Path(folder)/(name+'.log'),'w');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu if name=='plan' else perception),HF_HUB_OFFLINE='1',PYTHONHASHSEED='0',OMP_NUM_THREADS='1',CAP_HARNESS_SAM3_CHECKPOINT=str(B/'models/sam3/sam3.pt'),DETECTOR='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb')
    if name=='dino':env['PYTHONPATH']=''
    p=subprocess.Popen([python,'-u',str(SELF),'--kind',k,'--service',name],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);procs.append((p,log,name))
   end=time.time()+360
   while True:
    ready=[]
    for port in [base+12,base+14,base+18]:
     with socket.socket() as s:ready.append(s.connect_ex(('127.0.0.1',port))==0)
    if all(ready):break
    if time.time()>end or any(p.poll() is not None for p,_,_ in procs):raise RuntimeError('service startup '+str({n:Path(log.name).read_text()[-1600:] for _,log,n in procs}))
    time.sleep(3)
   for i in range(10,20):
    p=out/f'state_{i}/evaluation.json'
    if p.exists() and json.loads(p.read_text())['status']!='invalid':continue
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_EGL_DEVICE_ID=str(gpu),PYTHONHASHSEED='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(prefix=k+'-case-') as tmp,tempfile.TemporaryFile() as log:
     proc=subprocess.run([str(B/'envs/libero-safety/bin/python'),'-u',str(SELF),'--kind',k,'--worker',str(i),'--folder',tmp],env=env,stdout=log,stderr=log)
     if proc.returncode:log.seek(0);raise RuntimeError(log.read().decode(errors='replace')[-2000:])
    if json.loads(p.read_text())['status']=='invalid':break
  finally:
   for p,_,_ in procs:
    if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
   for p,log,_ in procs:
    try:p.wait(timeout=20)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    log.close()
   status(k,phase='services_closed');verify(k)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--kind',choices=list(S),required=True);p.add_argument('--service');p.add_argument('--worker',type=int);p.add_argument('--folder');p.add_argument('--launch',action='store_true');a=p.parse_args()
 if a.service:service(a.kind,a.service)
 elif a.worker is not None:worker(a.kind,a.worker,a.folder)
 elif a.launch:launch(a.kind)
