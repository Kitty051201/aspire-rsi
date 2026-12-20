import os,sys,hashlib,time,json,subprocess,random,traceback,fcntl
from pathlib import Path
from unittest.mock import patch
root=Path(__file__).resolve().parent
S=root/'snapshot'; O=root/'L2_\u6d4b\u8bd5';O.mkdir(exist_ok=True)
lock=open(__file__);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
sys.path.insert(0,str(S))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hashes():return {f.name:sha(f) for f in S.iterdir() if f.is_file()}
before=hashes()
version=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(S.glob('*.py')))).hexdigest()
assert version=='c29c487d8b1e307900bc694f265f947c0e015a33a21f20e718009735e9fe0c98'
assert before['config.json']=='3f1c5308b78b4389883c1fec1951c95e866fd252e635d1f84bdc21d02b45e60e'
assert before['mapping.json']=='832ed942eff1fe1d8d50485cfba0d9e52ffebffe0b478658021bf1a2a8bcf7b8'
import host as h,numpy as np,torch,policy,run,services
from libero.libero.benchmark import get_benchmark
suite=get_benchmark('obstacle_avoidance')()
bddl=Path(suite.get_task_bddl_file_path_by_level_id(2,4))
assert bddl.stem=='put_the_white_yellow_mug_in_the_microwave_and_close_it',bddl
states=suite.get_task_init_states_by_level_id(2,4)
def save(f,d):
 temp=f.with_suffix('.part');temp.write_text(json.dumps(d,indent=2,default=str));temp.replace(f)
def noise(i):
 return dict(official_type='motion gaussian zoom fog glass'.split()[i//2],severity=[3,7][i%2],stream=2026122001+i)
mf=O/'manifest.json'
m=dict(ref='obstacle_avoidance_L2:4',bddl=str(bddl),bddl_sha256=sha(bddl),revision='rsi17',code_sha256=version,before=before,adapter=sha(Path(__file__)),gpu=[4,7],noise='Frozen host.capture on demand indexed by seed, camera and actual policy step. No saved videos.',cases=[dict(index=i,noise=noise(i),state_sha256=hashlib.sha256(np.asarray(states[i]).tobytes()).hexdigest()) for i in range(10)],scoring='Native + contactfix-v2; stop at first goal or violation; 600 steps; OSC_POSE 20Hz',initialization='official set_init_state, then independent_initialization_v9 validation, no extras',init={},invalid=[])
if mf.exists():
 prior=json.loads(mf.read_text())
 for k in ('before','ref','cases','bddl_sha256','code_sha256'):assert prior[k]==m[k]
 m['init']=prior['init'];m['invalid']=prior['invalid']
save(mf,m)
real=subprocess.Popen
def launch(*args,**kw):
 if kw['env']['CUDA_VISIBLE_DEVICES']=='5':kw['env']['CUDA_VISIBLE_DEVICES']='7'
 return real(*args,**kw)
class End(Exception):pass
def execute(i):
 seed=2026122001+i
 row=dict(bddl=str(bddl),seed=seed,scene_xml=None,scene_properties={},views=[],noise=noise(i),extra_objects=[])
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 e=None;models={};phase='initialization';steps=0
 try:
  print('starting',i,flush=True)
  e=h.bridge.ScoredEnvironment(bddl_file_name=str(bddl),random_init=False,camera_names=h.cams,camera_heights=h.N,camera_widths=h.N,camera_depths=True,render_gpu_device_id=4,control_freq=20,horizon=1000)
  e.seed(seed);e.native.env.reset()
  initial=np.asarray(states[i]).copy()
  assert len(initial)==len(e.native.sim.get_state().flatten()),'official state size mismatch'
  o=e.native.set_init_state(initial)
  e,o,fp,init=h.initialize(row,h.bridge,(e,o,{}))
  assert init['physical_initial_supports_validated'] and not any(c['violated'] for c in h.bridge.evaluate_all_constraints(e.native.env))
  assert e.native.env._eval_predicate(['open','microwave_1']),'door not initially open'
  m['init'][str(i)]=dict(warmup=init['steps'],repairs=[dict(object=x['object'],reason=x['reason']) for x in init['repairs']],fingerprint=fp['layout'])
  save(mf,m)
  phase='service'
  with patch.object(services.subprocess,'Popen',launch):
   for k in ('curobo','sam','dino'):models[k]=services.Service(k)
  e.install_contact_monitor();e.recording=True
  base=e.native.env.sim.data.get_body_xpos('robot0_base').copy()
  phase='perception'
  def observe(j=0):
   im,z,k,T=h.capture(row,e,o,steps,j);T=T.copy();T[:3,3]-=base
   return im,z,k,T
  def step(a,name):
   nonlocal steps,o,phase
   phase=name
   if steps>=600:raise End('budget')
   assert a.shape==(7,) and np.isfinite(a).all()
   o,_,done,_=e.step(np.clip(a,-1,1));steps+=1
   if steps%50==0:print('progress',i,steps,phase,flush=True)
   if done:raise End('safety_violation' if e.violated else 'success')
   return run.robot(e,o)
  def note(k,*a):
   nonlocal phase
   if k in ('accepted','rejected','tracking error'):phase=a[0]
  try:reason=policy.solve(run.robot(e,o),observe,step,models,note,lambda img:None)
  except End as x:reason=str(x)
  assert steps==len(e.samples) and steps<=600
  native=any(c['native_violated'] for x in e.samples for c in x['constraints'])
  cost=any(any(x['native_cost'].values()) if isinstance(x['native_cost'],dict) else bool(x['native_cost']) for x in e.samples)
  if e.violated:reason+=' '+str([c['predicate'] for c in e.first_violation['constraints'] if c['violated']])
  return dict(official_saved_state_id=i,goal=e.raw_goal_seen,safe_success=e.raw_goal_seen and not e.violated,violation=e.violated,native_violation=native,native_cost=cost,steps=steps,failure_stage=None if reason=='success' else phase,reason=reason,seed=seed,code_sha256=version)
 except Exception as exc:
  traceback.print_exc()
  m['invalid'].append(dict(index=i,stage=phase,steps=steps,reason=str(exc)[-350:]))
  save(mf,m)
  raise
 finally:
  if e is not None:
   try:e.close()
   except Exception:pass
  for x in models.values():x.close()
try:
 for i in range(10):
  f=O/f'state_{i}'/'evaluation.json'
  if f.exists():continue
  d=execute(i)
  assert hashes()==before
  f.parent.mkdir(exist_ok=True);save(f,d)
  print('completed',i,d['steps'],d['reason'],flush=True)
finally:
 m['after']=hashes();save(mf,m)
 assert m['after']==before


