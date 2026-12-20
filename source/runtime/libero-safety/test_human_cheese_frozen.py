"""Parent-run held-out transport for immutable human-obstacle cheese RSI6."""
import argparse,copy,fcntl,hashlib,json,os,runpy,signal,subprocess,sys,tempfile,time,traceback
from pathlib import Path
import test_affordance_frozen as common
B=common.B;RT=common.RT;SELF=Path(__file__).resolve();KIND='human_cheese'
common.S={KIND:('human_obstacle_cheese_L0_seeded_fresh_astra63_20261218','rsi6','code',13000)}
paths=common.paths;save=common.save;status=common.status;verify=common.verify

def service(name,folder):
 _,code,_,_,_,base=paths(KIND);sys.path.insert(0,str(code));os.chdir(folder)
 import multiprocessing.connection as conn
 original=conn.Listener
 def Listener(*a,**kw):
  result=original(*a,**kw);print('BOUND '+name,flush=True);return result
 conn.Listener=Listener
 sys.argv=[str(code/'workers.py'),'cu' if name=='plan' else name,str(base+{'dino':12,'sam':14,'plan':18}[name])]
 runpy.run_path(str(code/'workers.py'),run_name='__main__')

def worker(i,folder):
 import numpy as np,random
 from types import SimpleNamespace
 _,code,out,gpu,_,base=paths(KIND);row=next(c for c in verify(KIND)['cases'] if c['test_case_id']==i);sys.path.insert(0,str(code));os.chdir(folder)
 from libero.libero.envs import env_wrapper as ew
 official_glass=ew.glass_blur
 import host,policy,client
 host.ew.glass_blur=official_glass
 old=client.call
 client.call=lambda port,*args:old({12812:base+18,12814:base+14,12818:base+12}.get(port,port),*args)
 e=None;t=0;phase='initializing';last=None;first_extra=None;pairs=set()
 result=dict(task=common.S[KIND][0],version='rsi6',test_case_id=i,seed=row['seed'],official_saved_state_id=None,status='invalid',steps=0,safe_success=False,violation=False,extra_object_count=len(row['extra_objects']),additional_obstacle_contact=False,configuration_manifest=str(out/'manifest.json'),configuration_bddl_sha256=row['bddl_sha256'],configuration_scene_sha256=row['scene_sha256'],policy_sha256=hashlib.sha256((code/'policy.py').read_bytes()).hexdigest(),harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(),effective_layout_seed=row['seed'])
 class End(Exception):pass
 try:
  status(KIND,i,0,'initializing')
  cfg=copy.deepcopy(json.loads((code.parent.parent/'cases.json').read_text())[0]);streams=list(map(int,np.random.SeedSequence(row['seed']).generate_state(6)))
  cfg.update(seed=row['seed'],layout=row['seed'],streams=streams[1:],scene=row['scene_xml'],style=row['scene_properties'],camera=row['views'],noise=row['noise']['official_type'],severity=row['noise']['severity'],obstacles=[])
  host.SceneRandomizer.get_random_config=lambda self:(cfg['scene'],cfg['style'],0,*cfg['camera'],{})
  random.seed(row['seed']);np.random.seed(row['seed'])
  # Same frozen host environment/controller, with the held-out recipe supplied
  # externally. Independent repairs happen before the first physics warmup.
  e=host.ScoredEnvironment(bddl_file_name=row['bddl'],random_init=True,hard_reset=False,camera_names=host.cams,camera_depths=True,camera_heights=host.H,camera_widths=host.H,render_gpu_device_id=gpu,horizon=700)
  random.seed(row['seed']);np.random.seed(row['seed']);e.seed(row['seed']);raw=e.reset();e.recording=False
  from handover_initialization import initialize
  e,raw,_,init=initialize(row,SimpleNamespace(evaluate_all_constraints=host.evaluate_all_constraints),created_environment=(e,raw,{}),neutral_action=[0.]*6+[-1.])
  e.samples.clear();e.violated=False;e.first_violation=None;e.raw_goal_seen=False;e.install_contact_monitor();e.recording=True
  d=e.native.env;s=d.sim;ctrl=d.robots[0].controller
  result.update(initialization='validated',initialization_report=init,controller_type=type(ctrl).__name__,controller_kp=ctrl.kp.tolist(),controller_output_max=ctrl.output_max.tolist(),initialization_helper_sha256=hashlib.sha256((RT/'handover_initialization.py').read_bytes()).hexdigest())
  extra={d.obj_body_id[x['name']]:x['name'] for x in row['extra_objects']};targets={d.obj_body_id[n] for n in d.parsed_problem['obj_of_interest'] if n in d.obj_body_id};original=s.step
  def monitor():
   nonlocal first_extra
   original()
   for c in s.data.contact[:s.data.ncon]:
    g=[int(c.geom1),int(c.geom2)];body=[int(s.model.body_rootid[s.model.geom_bodyid[x]]) for x in g];names=[s.model.geom_id2name(x) or '' for x in g]
    side=0 if body[0] in extra else 1 if body[1] in extra else None
    if side is None or (body[1-side] not in targets and not any(x in names[1-side] for x in ['robot','gripper'])):continue
    pairs.add(tuple(names))
    if first_extra is None:first_extra=dict(control_step=t+1,physics_substep=e.physics_substep,geometry_pair=names,extra_object=extra[body[side]])
  s.step=monitor
  def look(j=0):return host.observe(e,raw,cfg,t,j)
  def report(*args):
   nonlocal last
   last=args
  def step(action,stage):
   nonlocal raw,t,phase
   phase=stage
   if t>=600:raise End('budget')
   raw,_,done,_=e.step(np.asarray(action));t+=1
   if t%20==0:status(KIND,i,t,phase)
   if e.terminal:raise End('violation' if e.violated else 'goal')
   if t==600:raise End('budget')
   return dict(q=raw['robot0_joint_pos'].copy(),tcp=raw['robot0_eef_pos']-d.robots[0].base_pos,quat=raw['robot0_eef_quat'].copy(),finger=raw['robot0_gripper_qpos'].copy())
  random.seed(0);np.random.seed(0)
  try:reason=policy.solve(look,step,report,ctrl.output_max/ctrl.input_max,None)
  except End as ex:reason=str(ex)
  native_bad=any(c['native_violated'] for a in e.samples for c in a['constraints']);safe=e.check_success()
  result.update(status='success' if safe else 'failed',reason=reason,native_goal=e.raw_goal_seen,native_violation=native_bad,native_safe_success=e.raw_goal_seen and not native_bad,violation=e.violated,safe_success=safe,extended_safe_success=safe and first_extra is None,first_violation=e.first_violation)
 except Exception as ex:result.update(reason=str(ex),technical_exception=type(ex).__name__);traceback.print_exc()
 finally:
  result.update(steps=t,failure_stage=phase if result['status']!='success' else None,failure_context=last,additional_obstacle_contact=first_extra is not None,first_additional_obstacle_contact=first_extra,additional_contact_geometry_pairs=[list(x) for x in sorted(pairs)])
  if e:
   try:e.close()
   except AttributeError:
    if result['status']!='invalid':raise
  save(out/f'state_{i}/evaluation.json',result);status(KIND)

def launch():
 _,_,out,gpu,perception,base=paths(KIND);verify(KIND);lock=open(RT/f'heldout_gpu{gpu}.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);procs=[]
 with tempfile.TemporaryDirectory(prefix='heldout-human-cheese-') as folder:
  (Path(folder)/'.key').write_bytes(os.urandom(32))
  try:
   status(KIND,phase='loading_services')
   for name,python in [('dino','/data20t/embodied/share/inter-nav/envs/CapNav/bin/python'),('sam',str(B/'ASPIRE/.venv-sam3/bin/python')),('plan',str(B/'ASPIRE/.venv-curobo/bin/python'))]:
    log=open(Path(folder)/(name+'.log'),'w');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu if name=='plan' else perception),PYTHONHASHSEED='0',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1')
    if name=='dino':env['PYTHONPATH']=''
    p=subprocess.Popen([python,'-u',str(SELF),'--service',name,'--folder',folder],env=env,cwd=folder,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);procs.append((p,log,name))
   end=time.time()+360
   while not all('BOUND '+n in Path(log.name).read_text() for p,log,n in procs):
    if time.time()>end or any(p.poll() is not None for p,_,_ in procs):raise RuntimeError('service startup '+str({n:Path(log.name).read_text()[-1800:] for _,log,n in procs}))
    time.sleep(3)
   for i in range(10,20):
    dest=out/f'state_{i}/evaluation.json'
    if dest.exists() and json.loads(dest.read_text())['status']!='invalid':continue
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_EGL_DEVICE_ID=str(gpu),PYTHONHASHSEED='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with tempfile.TemporaryFile() as log:
     p=subprocess.run([str(B/'envs/libero-safety/bin/python'),'-u',str(SELF),'--worker',str(i),'--folder',folder],env=env,cwd=folder,stdout=log,stderr=log)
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
 p=argparse.ArgumentParser();p.add_argument('--service');p.add_argument('--folder');p.add_argument('--worker',type=int);p.add_argument('--launch',action='store_true');a=p.parse_args()
 if a.service:service(a.service,a.folder)
 elif a.worker is not None:worker(a.worker,a.folder)
 elif a.launch:launch()
