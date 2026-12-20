import sys,os,json,hashlib,random,ctypes,subprocess,contextlib,time,fcntl,tempfile
from pathlib import Path
from multiprocessing import Pipe
here=Path(__file__).resolve().parent
P=here.parent/'rsi4/program'
out=P.parent/'L2_\u6d4b\u8bd5'
sys.path.insert(0,str(P))
from host import np,sb,ini,ew,LA,CAMERA_NAMES,Image,get_real_depth_map,stream,h,get_benchmark,neutral
from policy import solve,Failed
expected='f729bdf667026846e09783225a5eca0f9e8df63e19f258da792a8d8cbf452ffb'
def verify():
 assert h((P/'manifest').read_bytes())==expected
 subprocess.run(['sha256sum','-c','manifest'],cwd=P,check=True,stdout=subprocess.DEVNULL)
verify()
class Done(Exception):pass
class Resource(Exception):pass
def free(i):return int(subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
def observe(e,o,t,seed,noise,severity):
 s=e.native.env.sim
 B=np.linalg.inv(LA._body_transform(s,'robot0_link0'))
 x=dict(q=o['robot0_joint_pos'].copy(),fingers=o['robot0_gripper_qpos'].copy(),tcp=B@LA._body_transform(s,'robot0_right_hand'),grip=B@LA._body_transform(s,'gripper0_eef'),t=t)
 for j,c in enumerate(CAMERA_NAMES):
  im=o[c+'_image']
  if not j:
   old=np.random.get_state();np.random.seed(stream(seed,c,t))
   try:im=getattr(ew,noise if noise=='fog' else noise+'_blur')(Image.fromarray(im),severity).astype('uint8')
   finally:np.random.set_state(old)
  x['rgb'+str(j)]=im[::-1].copy()
  x['depth'+str(j)]=get_real_depth_map(s,o[c+'_depth'][::-1,:,0]).astype('float32')
  x['T'+str(j)]=B@LA._camera_transform(s,c)@np.diag([1,-1,-1,1])
  x['F'+str(j)]=.5*len(im)/np.tan(np.radians(LA._camera_fovy(s,c))/2)
 return x
@contextlib.contextmanager
def workers():
 procs={}
 try:
  for k in ('sam','dino','cu'):
   a,b=Pipe();gpu=0 if k=='cu' else 2
   py=Path(os.environ['ASPIRE_REPO'])/('.venv-'+('curobo' if k=='cu' else 'sam3'))/'bin/python'
   if k=='dino':py=Path('/data20t/embodied/share/inter-nav/envs/CapNav/bin/python')
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',PYTHONPATH=os.environ['ASPIRE_REPO']+'/src')
   log=tempfile.TemporaryFile(dir=here)
   p=subprocess.Popen([str(py),'-u',str(P/'worker.py'),k,str(b.fileno())],pass_fds=[b.fileno()],env=env,cwd=P,stdout=log,stderr=log)
   b.close();procs[k]=(a,p,log)
  def call(k,op,*args):
   a,p,log=procs[k]
   try:
    a.send((op,args))
    if not a.poll(600):raise TimeoutError(op)
    ok,y=a.recv()
   except (OSError,EOFError):
    log.seek(0);raise RuntimeError(k+' '+log.read().decode(errors='replace')[-420:])
   if not ok:raise RuntimeError(y[-420:])
   return y
  yield call
 finally:
  for a,p,log in procs.values():
   a.close()
   if p.poll() is None:p.terminate()
   try:p.wait(timeout=8)
   except subprocess.TimeoutExpired:p.kill();p.wait()
   log.close()
def run(i,file,state):
 seed=2026122001+i;noise='motion gaussian zoom fog glass'.split()[i//2];severity=(3,7)[i%2]
 result=dict(simulation_gpu=0,vision_gpu=2,task='obstacle_avoidance_L2:1',official_saved_state_id=i,seed=seed,noise=noise,severity=severity,version='rsi4',version_hash=expected,adapter_hash=h(Path(__file__).read_bytes()),bddl_hash=h(file.read_bytes()),state_hash=h(np.asarray(state).tobytes()),steps=0,status='invalid_initialization',failure_stage='initialization',reason=None,goal=None,safe_success=None,violation=None,native=None)
 e=None;stage='initialization'
 try:
  random.seed(seed);np.random.seed(seed);ctypes.CDLL(None).srand(seed)
  e=sb.ScoredEnvironment(bddl_file_name=str(file),random_init=False,camera_names=list(CAMERA_NAMES),camera_heights=384,camera_widths=384,camera_depths=True,controller='JOINT_POSITION',control_freq=20,horizon=1000)
  d=e.native.env
  assert not d.noise
  random.seed(seed);e.seed(seed);d.reset()
  o=e.set_init_state(state)
  r=dict(seed=seed,bddl=str(file),scene_xml=d.scene_xml,scene_properties=d.scene_properties,views=[],noise=dict(official_type=noise,severity=severity),extra_objects=[])
  obj=e;e=None
  e,o,_,init=ini.initialize(r,sb,(obj,o,{}),neutral_action=neutral)
  result['initialization']=dict(steps=init['steps'],repairs=[(a['object'],a['reason']) for a in init['repairs']],layout=init['layout_fingerprint'],verified=init['physical_initial_supports_validated'])
  result['status']='invalid_technical';stage='perception'
  c=d.robots[0].controller
  c.kp[:]=300;c.kd[:]=2*np.sqrt(300);c.output_max[:]=.11;c.output_min[:]=-.11;c.action_scale=None
  e.install_contact_monitor();e.recording=True
  def step(action,phase):
   nonlocal stage
   stage=phase
   if result['steps']>=600:raise Failed('budget')
   raw,_,done,_=e.step(action);result['steps']+=1
   if result['steps']%50==0:print(i,stage,result['steps'],flush=True)
   if done:raise Done
   return observe(e,raw,result['steps'],seed,noise,severity)
  def note(name,data,*args):
   nonlocal stage
   if name in ('rejected','route','payload conflict'):stage=data['stage']
  with workers() as svc:
   reason='goal unmet'
   try:solve(observe(e,o,0,seed,noise,severity),step,note,svc,lambda *args:None)
   except Done:reason='safety_violation' if e.violated else 'safe_success'
   except Failed as err:reason=str(err)
  assert result['steps']==len(e.samples)
  nv=any(any(s['native_cost'].values()) for s in e.samples)
  ok=bool(e.check_success())
  result.update(goal=e.raw_goal_seen,violation=e.violated,safe_success=ok,status='success' if ok else 'failure',reason=reason,failure_stage=None if ok else stage,native=dict(goal=e.raw_goal_seen,violation=nv,safe_success=e.raw_goal_seen and not nv),scoring='contactfix-v2')
  if e.first_violation:result['violated_predicates']=[x['predicate'] for x in e.first_violation['constraints'] if x['violated']]
 except Exception as ex:
  result.update(failure_stage=stage,reason=type(ex).__name__+' '+str(ex)[-420:])
  if 'out of memory' in str(ex).lower():result['status']='invalid_resource'
 finally:
  if e is not None:e.close()
 return result
if __name__=='__main__':
 lock=open(here/'run_l2.py','r')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 b=get_benchmark('obstacle_avoidance')()
 file=Path(b.get_task_bddl_file_path_by_level_id(2,1))
 assert file.stem=='pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy'
 states=b.get_task_init_states_by_level_id(2,1)
 assert len(states)>=10
 print('validated',file,flush=True)
 try:
  for i in range(10):
   f=out/('state_'+str(i))/'evaluation.json'
   old=json.loads(f.read_text()) if f.exists() else {}
   if old.get('status') in ('success','failure'):continue
   a,bfree=free(0),free(2)
   if a<9000 or bfree<11500:print('WAIT',i,a,bfree,flush=True);break
   print('begin',i,flush=True)
   r=run(i,file,states[i])
   if old:r['prior_invalid']=old.get('prior_invalid',[])+[old['reason']]
   f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2));tmp.replace(f)
   print(i,r['status'],r['steps'],r['reason'],flush=True)
   if r['status'].startswith('invalid'):break
 finally:verify();print('manifest confirmed',flush=True)
