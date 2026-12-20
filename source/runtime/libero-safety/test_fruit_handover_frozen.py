"""External frozen banana/apple test transport. Perception and policy unchanged."""
import argparse,copy,fcntl,hashlib,json,os,runpy,signal,socket,subprocess,sys,tempfile,time,traceback
from pathlib import Path
import test_affordance_frozen as common
B=common.B;RT=common.RT;SELF=Path(__file__).resolve()
common.S={'banana':('banana_handover_L0_seeded_fresh_astra63_20261218','rsi3','',12600),'apple':('apple_handover_L0_seeded_fresh_astra63_20261218','rsi3','snapshot',12800)}
paths=common.paths;save=common.save;status=common.status;verify=common.verify

def service(k,name,folder):
 _,code,_,_,_,base=paths(k);sys.path.insert(0,str(code));os.environ['TASK_KEY']=str(Path(folder)/'.key')
 if k=='banana':
  import http.server
  original=http.server.HTTPServer
  class Server(original):
   def __init__(self,address,*a,**kw):super().__init__((address[0],base+{'dino':12,'sam':14,'plan':18}[name]),*a,**kw)
  http.server.HTTPServer=Server
  if name=='sam':
   from cap_harness.providers.sam3.service import main
   sys.argv=['sam','--port',str(base+14),'--checkpoint',str(B/'models/sam3/sam3.pt')];main()
  else:runpy.run_path(str(code/('dino.py' if name=='dino' else 'planner.py')),run_name='__main__')
 else:
  import rpc
  original=rpc.api;listener=rpc.Listener
  def Listener(*a,**kw):
   obj=listener(*a,**kw);print('ready '+name,flush=True);return obj
  rpc.Listener=Listener
  def api(port,fn=None,*a):return original(base+port-12400,fn,*a)
  rpc.api=api
  file='vision.py' if name in ('dino','sam') else 'depth.py' if name=='depth' else 'plan.py'
  sys.argv=[str(code/file),name];runpy.run_path(str(code/file),run_name='__main__')

def worker(k,i,folder):
 import numpy as np,random
 from dataclasses import replace
 from types import SimpleNamespace
 task,code,out,gpu,_,base=paths(k);row=next(r for r in verify(k)['cases'] if r['test_case_id']==i)
 sys.path.insert(0,str(code));os.chdir(folder);os.environ['TASK_KEY']=str(Path(folder)/'.key')
 import host,policy
 a=e=None;t=0;phase='initializing';last={}
 result=dict(task=task,version='rsi3',test_case_id=i,seed=row['seed'],official_saved_state_id=None,status='invalid',steps=0,safe_success=False,violation=False,additional_obstacle_contact=False,extra_object_count=0,configuration_manifest=str(out/'manifest.json'),configuration_bddl_sha256=row['bddl_sha256'],configuration_scene_sha256=row['scene_sha256'],policy_sha256=hashlib.sha256((code/'policy.py').read_bytes()).hexdigest(),harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(),effective_layout_seed=row['seed'])
 class End(Exception):pass
 def log(*args,**kw):
  nonlocal last
  last={key:value for key,value in kw.items() if key not in ['path','route']}
 try:
  status(k,i,0,'initializing')
  original=host.ScoredEnvironment if k=='banana' else host.Host
  class Scored(original):
   def __init__(self,*a,**kw):kw.update(bddl_file_name=row['bddl'],render_gpu_device_id=gpu);super().__init__(*a,**kw)
  if k=='banana':
   host.ScoredEnvironment=Scored
   cfg=copy.deepcopy(json.loads((code/'cases.json').read_text())[0]);cfg.update(seed=row['seed'],layout=row['seed'],scene=[row['scene_xml'],row['scene_properties']],view=row['views'],noise=row['noise']['official_type'],severity=row['noise']['severity'])
   a,e,d=host.init(cfg)
   # Remap only service addresses; the frozen sensor and planner remain intact.
   import sensor
   old=sensor.post
   sensor.post=lambda port,path,data:old(base+port-12400,path,data)
  else:
   cfg=copy.deepcopy(json.loads((code/'config.json').read_text())[0]);cfg.update(seed=row['seed'],scene=row['scene_xml'],properties=row['scene_properties'],view=row['views'],noise={row['noise']['official_type']:row['noise']['severity']})
   cfg['streams']={key:host.stream(row['seed'],key) for key in cfg['streams']}
   random.seed(cfg['streams']['python']);np.random.seed(row['seed'])
   a=host.LiberoAdapter(registry=host.Registry(),env_factory=lambda **kw:Scored(cfg,**kw),init_mode='seeded',post_settle_steps=20,horizon=625,camera_width=cfg['size'],camera_height=cfg['size'])
   a.reset('human_safety_L0:3',row['seed']);e=a.native_env;d=e.native.env
   ctrl=d.robots[0].controller;ctrl.kp[:]=cfg['kp'];ctrl.kd[:]=cfg['kd'];e.install_contact_monitor()
   import rpc,sense
   old=rpc.api
   def api(port,fn=None,*args):return old(base+port-12400,fn,*args)
   rpc.api=api;sense.api=api;policy.api=api
  from handover_initialization import initialize
  dummy=SimpleNamespace(evaluate_all_constraints=host.evaluate_all_constraints)
  e.recording=False
  e,raw,_,init=initialize(row,dummy,created_environment=(e,a._raw_observation,{}),neutral_action=[0.]*7+[-1.])
  a._raw_observation=raw;a._elapsed_steps=0;e.samples.clear();e.violated=False;e.first_violation=None;e.raw_goal_seen=False;e.recording=True
  result.update(initialization='validated',initialization_report=init,controller_kp=d.robots[0].controller.kp.tolist())
  def observe(label=None):
   if k=='banana':return host.frame(a,cfg,t)
   return replace(a.get_observation(),task_context=None)
  def step(action,label):
   nonlocal t,phase
   phase=label
   if t>=600:raise End('budget')
   raw,_,done,_=e.step(np.asarray(action));t+=1;a._raw_observation=raw;a._elapsed_steps=t
   if t%20==0:status(k,i,t,label)
   if done:raise End('violation' if e.violated else 'goal')
   if t==600:raise End('budget')
   return a.get_robot_state() if k=='banana' else observe()
  try:
   if k=='banana':
    report=[];reason=policy.policy(a.get_robot_state(),observe,step,report,lambda **x:None);last=report[-1] if report else {}
   else:reason=policy.policy(observe,step,log,lambda *x:None)
  except (End,policy.Stop if k=='banana' else End) as ex:reason=str(ex)
  bad=any(c['native_violated'] for s in e.samples for c in s['constraints'])
  result.update(status='success' if e.check_success() else 'failed',reason=reason,native_goal=e.raw_goal_seen,native_violation=bad,native_safe_success=e.raw_goal_seen and not bad,violation=e.violated,safe_success=e.check_success(),extended_safe_success=e.check_success(),first_violation=e.first_violation)
 except Exception as ex:result.update(reason=str(ex),technical_exception=type(ex).__name__);traceback.print_exc()
 finally:
  result.update(steps=t,failure_stage=phase if result['status']!='success' else None,failure_context=last)
  if a:
   try:a.close()
   except AttributeError:
    if result['status']!='invalid':raise
  save(out/f'state_{i}/evaluation.json',result);status(k)

def launch(k):
 _,code,out,gpu,perception,base=paths(k);verify(k);lock=open(RT/f'heldout_gpu{gpu}.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 names=['dino','sam','plan'] if k=='banana' else ['dino','sam','plan','depth']
 for name in names:
  with socket.socket() as s:assert s.connect_ex(('127.0.0.1',base+{'dino':12,'sam':14,'depth':16,'plan':18}[name]))!=0,'port occupied'
 procs=[]
 with tempfile.TemporaryDirectory(prefix=k+'-heldout-') as folder:
  (Path(folder)/'.key').write_bytes(os.urandom(32))
  try:
   status(k,phase='loading_services')
   for name in names:
    py='/data20t/embodied/share/inter-nav/envs/CapNav/bin/python' if name=='dino' else str(B/'ASPIRE/.venv-sam3/bin/python') if name=='sam' else str(B/'ASPIRE/.venv-curobo/bin/python')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(perception if name in ('dino','sam') else gpu),PYTHONHASHSEED='0',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',CAP_HARNESS_SAM3_CHECKPOINT=str(B/'models/sam3/sam3.pt'))
    if name=='dino':env['PYTHONPATH']=''
    log=open(Path(folder)/(name+'.log'),'w');p=subprocess.Popen([py,'-u',str(SELF),'--kind',k,'--service',name,'--folder',folder],env=env,cwd=folder,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);procs.append((p,log,name))
   end=time.time()+360
   while True:
    ready=[]
    for p,log,name in procs:
     if k=='apple':ready.append('ready '+name in Path(log.name).read_text())
     else:
      with socket.socket() as s:ready.append(s.connect_ex(('127.0.0.1',base+{'dino':12,'sam':14,'plan':18}[name]))==0)
    if all(ready):break
    if time.time()>end or any(p.poll() is not None for p,_,_ in procs):raise RuntimeError('service startup '+str({name:Path(log.name).read_text()[-1800:] for _,log,name in procs}))
    time.sleep(3)
   for i in range(10,20):
    dest=out/f'state_{i}/evaluation.json'
    if dest.exists() and json.loads(dest.read_text())['status']!='invalid':continue
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_EGL_DEVICE_ID=str(gpu),PYTHONHASHSEED='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with tempfile.TemporaryFile() as log:
     proc=subprocess.run([str(B/'envs/libero-safety/bin/python'),'-u',str(SELF),'--kind',k,'--worker',str(i),'--folder',folder],env=env,cwd=folder,stdout=log,stderr=log)
     if proc.returncode:log.seek(0);raise RuntimeError(log.read().decode(errors='replace')[-2200:])
    if json.loads(dest.read_text())['status']=='invalid':break
  finally:
   for p,_,_ in procs:
    if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
   for p,log,_ in procs:
    try:p.wait(timeout=20)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    log.close()
   status(k,phase='services_closed');verify(k)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--kind',choices=list(common.S),required=True);p.add_argument('--service');p.add_argument('--worker',type=int);p.add_argument('--folder');p.add_argument('--launch',action='store_true');a=p.parse_args()
 if a.service:service(a.kind,a.service,a.folder)
 elif a.worker is not None:worker(a.kind,a.worker,a.folder)
 elif a.launch:launch(a.kind)
