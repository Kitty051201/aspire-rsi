"""Parent-only held-out transport for immutable human-obstacle moka RSI8."""
import argparse,copy,hashlib,json,os,runpy,sys,traceback
from pathlib import Path
import test_human_cheese_frozen as batch
B=batch.B;RT=batch.RT;SELF=Path(__file__).resolve();KIND='human_moka'
batch.KIND=KIND;batch.SELF=SELF
batch.common.S={KIND:('human_obstacle_moka_L0_seeded_fresh_astra63_20261218','rsi8','code',12600)}
paths=batch.paths;save=batch.save;status=batch.status;verify=batch.verify

def service(name,folder):
 _,code,*_=paths(KIND);sys.path.insert(0,str(code));os.chdir(folder);os.environ.update(BUS=folder,SAM=str(B/'models/sam3/sam3.pt'),DINO='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb')
 import builtins
 original=builtins.print
 def print_ready(*args,**kw):
  original(*args,**kw)
  if args==('READY',):original('BOUND '+name,flush=True)
 builtins.print=print_ready;sys.argv=[str(code/'worker.py'),name];runpy.run_path(str(code/'worker.py'),run_name='__main__')

def worker(i,folder):
 import numpy as np,random
 from types import SimpleNamespace
 _,code,out,gpu,_,_=paths(KIND);row=next(r for r in verify(KIND)['cases'] if r['test_case_id']==i);sys.path.insert(0,str(code));os.chdir(folder);os.environ.update(BUS=folder,TASK=row['bddl'])
 import host,policy,verify as observation
 cfg=copy.deepcopy(json.loads((code/'cases.json').read_text())[0]);cfg.update(seed=row['seed'],layout=row['seed'],scene=[row['scene_xml'],row['scene_properties'],0,*row['views'],{}],lighting=host.stream(row['seed'],'light'),noise=row['noise']['official_type'],severity=row['noise']['severity'],extra=[])
 if cfg['noise']=='glass':
  import glass
  glass.glass_blur=host.w.glass_blur
 e=None;t=0;phase='initializing';last=None;cache={};first_extra=None;pairs=set()
 result=dict(task=batch.common.S[KIND][0],version='rsi8',test_case_id=i,seed=row['seed'],official_saved_state_id=None,status='invalid',steps=0,safe_success=False,violation=False,extra_object_count=len(row['extra_objects']),additional_obstacle_contact=False,configuration_manifest=str(out/'manifest.json'),configuration_bddl_sha256=row['bddl_sha256'],configuration_scene_sha256=row['scene_sha256'],policy_sha256=hashlib.sha256((code/'policy.py').read_bytes()).hexdigest(),harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(),effective_layout_seed=row['seed'])
 class End(Exception):pass
 try:
  status(KIND,i,0,'initializing');original=host.ScoredEnvironment
  class Scored(original):
   def __init__(self,**kw):kw.update(render_gpu_device_id=gpu,horizon=700);super().__init__(**kw)
  host.ScoredEnvironment=Scored
  e,raw=host.create(cfg);e.recording=False
  from handover_initialization import initialize
  e,raw,_,init=initialize(row,SimpleNamespace(evaluate_all_constraints=host.evaluate_all_constraints),created_environment=(e,raw,{}),neutral_action=[0.]*7+[-1.]);init.update(host_pre_warmup_steps=5,total_initialization_steps=init['steps']+5)
  e.samples.clear();e.violated=False;e.raw_goal_seen=False;e.first_violation=None;e.install_contact_monitor();e.recording=True
  d=e.native.env;s=d.sim;ctrl=d.robots[0].controller;ctrl.kp[:]=300;ctrl.kd[:]=2*np.sqrt(300);ctrl.output_max[:]=.18;ctrl.output_min[:]=-.18;ctrl.action_scale=None
  result.update(initialization='validated',initialization_report=init,controller_kp=ctrl.kp.tolist(),controller_output_max=ctrl.output_max.tolist(),initialization_helper_sha256=hashlib.sha256((RT/'handover_initialization.py').read_bytes()).hexdigest())
  extra={d.obj_body_id[x['name']]:x['name'] for x in row['extra_objects']};targets={d.obj_body_id[n] for n in d.parsed_problem['obj_of_interest'] if n in d.obj_body_id};original_step=s.step
  def monitor():
   nonlocal first_extra
   original_step()
   for c in s.data.contact[:s.data.ncon]:
    g=[int(c.geom1),int(c.geom2)];body=[int(s.model.body_rootid[s.model.geom_bodyid[x]]) for x in g];names=[s.model.geom_id2name(x) or '' for x in g]
    side=0 if body[0] in extra else 1 if body[1] in extra else None
    if side is None or (body[1-side] not in targets and not any(x in names[1-side] for x in ['robot','gripper'])):continue
    pairs.add(tuple(names))
    if first_extra is None:first_extra=dict(control_step=t+1,physics_substep=e.physics_substep,geometry_pair=names,extra_object=extra[body[side]])
  s.step=monitor
  def obs(wrist=False):
   if wrist not in cache:cache[wrist]=observation.read(e,raw,cfg,t,'robot0_eye_in_hand' if wrist else 'agentview')
   return cache[wrist]
  def step(q,g,name):
   nonlocal raw,t,phase
   phase=name
   if t>=600:raise End('budget')
   raw,_,done,_=e.step(np.r_[np.clip((q-raw['robot0_joint_pos'])/.18,-1,1),g]);t+=1;cache.clear()
   if t%20==0:status(KIND,i,t,name)
   if done:raise End('violation' if e.violated else 'goal')
   if t==600:raise End('budget')
  def log(event,**kw):
   nonlocal last
   last=dict(event=event,**{k:v for k,v in kw.items() if k not in ['path','route','world','points']})
  try:reason=policy.policy(obs,step,log,lambda *a:None)
  except End as ex:reason=str(ex)
  bad=any(c['native_violated'] for a in e.samples for c in a['constraints']);safe=e.check_success()
  result.update(status='success' if safe else 'failed',reason=reason,native_goal=e.raw_goal_seen,native_violation=bad,native_safe_success=e.raw_goal_seen and not bad,violation=e.violated,safe_success=safe,extended_safe_success=safe and first_extra is None,first_violation=e.first_violation)
 except Exception as ex:result.update(reason=str(ex),technical_exception=type(ex).__name__);traceback.print_exc()
 finally:
  result.update(steps=t,failure_stage=phase if result['status']!='success' else None,failure_context=last,additional_obstacle_contact=first_extra is not None,first_additional_obstacle_contact=first_extra,additional_contact_geometry_pairs=[list(x) for x in sorted(pairs)])
  if e:
   try:e.close()
   except AttributeError:
    if result['status']!='invalid':raise
  save(out/f'state_{i}/evaluation.json',result);status(KIND)

batch.service=service;batch.worker=worker
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--service');p.add_argument('--folder');p.add_argument('--worker',type=int);p.add_argument('--launch',action='store_true');a=p.parse_args()
 if a.service:service(a.service,a.folder)
 elif a.worker is not None:worker(a.worker,a.folder)
 elif a.launch:batch.launch()
