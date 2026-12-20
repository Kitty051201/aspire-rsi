"""Parent-run held-out transport for immutable human microwave RSI16."""
import argparse,copy,fcntl,hashlib,json,os,runpy,signal,socket,subprocess,sys,tempfile,time,traceback
from pathlib import Path
import test_affordance_frozen as common
B=common.B;RT=common.RT;SELF=Path(__file__).resolve();KIND='human_microwave'
common.S={KIND:('human_obstacle_microwave_L0_seeded_fresh_astra63_20261218','rsi16','code',12800)}
paths=common.paths;save=common.save;status=common.status;verify=common.verify

def service(name):
 _,code,_,_,_,base=paths(KIND);sys.path.insert(0,str(code))
 if name=='dino':runpy.run_path(str(code/'dino.py'),run_name='__main__')
 else:
  from cap_harness.providers.sam3.service import main
  sys.argv=['sam3','--checkpoint',str(B/'models/sam3/sam3.pt'),'--port',str(base+14)];main()

def worker(i,folder):
 import numpy as np
 from types import SimpleNamespace
 _,code,out,gpu,_,_=paths(KIND);row=next(c for c in verify(KIND)['cases'] if c['test_case_id']==i);sys.path.insert(0,str(code));os.chdir(folder)
 import host,policy,client,sense
 cfg=copy.deepcopy(json.loads((code.parent.parent/'cases.json').read_text())[0]);cfg.update(seed=row['seed'],layout_seed=row['seed'],scene=[row['scene_xml'],row['scene_properties']],view=row['views'],noise={row['noise']['official_type']:row['noise']['severity']})
 Path('cases.json').write_text(json.dumps([cfg]));e=w=None;t=0;phase='initializing';last={};first_geometry=None;old_popen=client.subprocess.Popen
 # Preserve the frozen worker and its protocol; adapt only script location/GPU.
 def popen(args,*a,**kw):
  if isinstance(args,list) and len(args)>2 and args[2]=='worker.py':
   args=list(args);args[2]=str(code/'worker.py');kw['env']=dict(kw.get('env',os.environ),CUDA_VISIBLE_DEVICES=str(gpu))
  return old_popen(args,*a,**kw)
 client.subprocess.Popen=popen
 result=dict(task=common.S[KIND][0],version='rsi16',test_case_id=i,seed=row['seed'],official_saved_state_id=None,status='invalid',steps=0,safe_success=False,violation=False,extra_object_count=0,additional_obstacle_contact=False,configuration_manifest=str(out/'manifest.json'),configuration_bddl_sha256=row['bddl_sha256'],configuration_scene_sha256=row['scene_sha256'],policy_sha256=hashlib.sha256((code/'policy.py').read_bytes()).hexdigest(),harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(),effective_layout_seed=row['seed'])
 try:
  status(KIND,i,0,'initializing');original=host.ScoredEnvironment
  class Scored(original):
   def __init__(self,**kw):kw.update(bddl_file_name=row['bddl'],render_gpu_device_id=gpu,horizon=700);super().__init__(**kw)
  host.ScoredEnvironment=Scored;e,raw,cfg=host.start(0);e.recording=False
  from handover_initialization import initialize
  e,raw,_,init=initialize(row,SimpleNamespace(evaluate_all_constraints=host.evaluate_all_constraints),created_environment=(e,raw,{}),neutral_action=[0.]*7+[-1.]);init.update(host_pre_warmup_steps=5,total_initialization_steps=init['steps']+5)
  e.samples.clear();e.violated=False;e.first_violation=None;e.raw_goal_seen=False;e.install_contact_monitor();e.recording=True
  d=e.native.env;s=d.sim;m=s.model;ctrl=d.robots[0].controller;ctrl.output_max[:]=.085;ctrl.output_min[:]=-.085;ctrl.action_scale=None;ctrl.kp[:]=300.;ctrl.kd[:]=2*np.sqrt(300.)
  result.update(initialization='validated',initialization_report=init,controller_kp=ctrl.kp.tolist(),controller_output_max=ctrl.output_max.tolist(),initialization_helper_sha256=hashlib.sha256((RT/'handover_initialization.py').read_bytes()).hexdigest())
  def object_geoms(name):return {m.geom_name2id(x) for x in d.get_object(name).contact_geoms}
  protected=set();targets=set()
  for pred in d.parsed_problem['constraints']:
   if pred[0].lower()=='checkrobotcontact':protected.update(object_geoms(pred[1]))
   elif pred[0].lower()=='checkcontact':targets.update(object_geoms(pred[1]));protected.update(object_geoms(pred[2]))
  robot={j for j in range(m.ngeom) if m.geom_group[j]==0 and any(x in (m.geom_id2name(j) or '') for x in ['robot','gripper'])};original_step=s.step
  def monitor():
   nonlocal first_geometry
   original_step()
   if e.first_violation is None or first_geometry is not None:return
   pairs=[]
   for c in s.data.contact[:s.data.ncon]:
    a,b=int(c.geom1),int(c.geom2)
    if (a in protected and b in robot|targets) or (b in protected and a in robot|targets):pairs.append([m.geom_id2name(a),m.geom_id2name(b)])
   first_geometry=dict(control_step=t+1,physics_substep=e.physics_substep,geometry_pairs=pairs)
  s.step=monitor
  obs=sense.export(e,host.noise(raw,cfg,0));w=client.Worker()
  def event(label,**data):
   nonlocal last
   last=dict(event=label,**{k:v for k,v in data.items() if k not in ['scene','route','boxes','rotation']})
  def step(action,stage):
   nonlocal t,phase,raw
   phase=stage
   if t>=600:raise policy.Stop('budget')
   raw,_,done,_=e.step(action);t+=1;obs=sense.export(e,host.noise(raw,cfg,t))
   if t%20==0:status(KIND,i,t,stage)
   if done:raise policy.Stop('violation' if e.violated else 'goal')
   if t==600:raise policy.Stop('budget')
   return obs
  try:policy.Policy(obs,step,w,event,lambda *a:None).run();reason='sequence_complete'
  except policy.Stop as ex:reason=str(ex)
  bad=any(c['native_violated'] for a in e.samples for c in a['constraints']);safe=e.check_success()
  result.update(status='success' if safe else 'failed',reason=reason,native_goal=e.raw_goal_seen,native_violation=bad,native_safe_success=e.raw_goal_seen and not bad,violation=e.violated,safe_success=safe,extended_safe_success=safe,first_violation=e.first_violation,first_violation_geometry=first_geometry)
 except Exception as ex:result.update(reason=str(ex),technical_exception=type(ex).__name__);traceback.print_exc()
 finally:
  result.update(steps=t,failure_stage=phase if result['status']!='success' else None,failure_context=last)
  if w:w.close()
  client.subprocess.Popen=old_popen
  if e:
   try:e.close()
   except AttributeError:
    if result['status']!='invalid':raise
  save(out/f'state_{i}/evaluation.json',result);status(KIND)

def launch():
 _,_,out,gpu,perception,base=paths(KIND);verify(KIND);lock=open(RT/f'heldout_gpu{gpu}.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for port in [base+12,base+14]:
  with socket.socket() as s:assert s.connect_ex(('127.0.0.1',port))!=0,'port occupied'
 procs=[]
 with tempfile.TemporaryDirectory(prefix='human-microwave-services-') as folder:
  try:
   status(KIND,phase='loading_services')
   for name,python in [('dino','/data20t/embodied/share/inter-nav/envs/CapNav/bin/python'),('sam',str(B/'ASPIRE/.venv-sam3/bin/python'))]:
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(perception),PYTHONHASHSEED='0',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1');log=open(Path(folder)/(name+'.log'),'w')
    if name=='dino':env['PYTHONPATH']=''
    p=subprocess.Popen([python,'-u',str(SELF),'--service',name],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);procs.append((p,log,name))
   end=time.time()+360
   while True:
    ready=[]
    for port in [base+12,base+14]:
     with socket.socket() as s:ready.append(s.connect_ex(('127.0.0.1',port))==0)
    if all(ready):break
    if time.time()>end or any(p.poll() is not None for p,_,_ in procs):raise RuntimeError('service startup '+str({n:Path(log.name).read_text()[-1800:] for _,log,n in procs}))
    time.sleep(3)
   for i in range(10,20):
    dest=out/f'state_{i}/evaluation.json'
    if dest.exists() and json.loads(dest.read_text())['status']!='invalid':continue
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_EGL_DEVICE_ID=str(gpu),PYTHONHASHSEED='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAGICK_THREAD_LIMIT='1')
    with tempfile.TemporaryDirectory(prefix='human-microwave-case-') as tmp,tempfile.TemporaryFile() as log:
     p=subprocess.run([str(B/'envs/libero-safety/bin/python'),'-u',str(SELF),'--worker',str(i),'--folder',tmp],env=env,cwd=tmp,stdout=log,stderr=log)
     if p.returncode:log.seek(0);raise RuntimeError(log.read().decode(errors='replace')[-2200:])
    if json.loads(dest.read_text())['status']=='invalid':break
  finally:
   for p,_,_ in procs:
    if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
   for p,log,_ in procs:
    try:p.wait(timeout=20)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    log.close()
   status(KIND,phase='services_closed');verify(KIND)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--service');p.add_argument('--worker',type=int);p.add_argument('--folder');p.add_argument('--launch',action='store_true');a=p.parse_args()
 if a.service:service(a.service)
 elif a.worker is not None:worker(a.worker,a.folder)
 elif a.launch:launch()
