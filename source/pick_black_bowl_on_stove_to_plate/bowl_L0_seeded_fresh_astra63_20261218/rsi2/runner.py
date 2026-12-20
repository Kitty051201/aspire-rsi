import os,sys,json,time,signal,traceback,hashlib,subprocess,shutil,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
args=sys.argv[1:]
planning='--planning-video' in args
if planning:args.remove('--planning-video')
v=Path(__file__).resolve().parent.name
if v!='baseline':assert v=='rsi'+str(int(v[3:])) and 1<=int(v[3:])<=20
ids=list(map(int,args));assert set(ids)<=set(range(10)) and (v!='baseline' or ids==[0])
os.chdir(Path(__file__).resolve().parent)
end=datetime.datetime.fromisoformat('2026-12-18T23:06:12+00:00').timestamp()
import fcntl
lock=open(ROOT/'simulation.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def dump(p,d):
 p=Path(p);tmp=p.with_suffix('.new');tmp.write_text(json.dumps(d,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v)));tmp.replace(p)
folder=Path('series')/('B0' if v=='baseline' else 'C1')/'development'
folder.mkdir(exist_ok=True,parents=True)
def status(i=None,t=0,stage='idle'):
 data=dict(version=v,seed=2026121801+i if i!=None else None,steps=t,stage=stage,success=[],failed=[],invalid=[],untested=[],developer_stopped=[],consumed={},changes=Path('change.txt').read_text(),start_time_utc='2026-12-18T08:06:12Z',deadline_utc='2026-12-18T23:06:12Z',remaining_seconds=int(end-time.time()))
 for j in range(10):
  p=folder/f'state_{j}/evaluation.json'
  if p.exists():
   a=json.loads(p.read_text());data[a['status']].append(j);data['consumed'][j]=a['steps']
  elif j!=i:data['untested'].append(j)
 data['completed']=len(data['success'])+len(data['failed'])
 dump(ROOT/'status.json',data)
if time.time()>=end:sys.exit(1)
status(ids[0],0,'loading')
from host import *
from repair import validate
import policy, imageio_ffmpeg as ff
from PIL import ImageDraw
class Finish(Exception):pass
class Video:
 def __init__(self,p,n):
  self.p=p
  self.pipe=subprocess.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{n}x{n}','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(p)],stdin=subprocess.PIPE)
 def put(self,rgb):self.pipe.stdin.write(np.asarray(rgb).tobytes())
 def close(self):
  self.pipe.stdin.close();assert self.pipe.wait()==0
  subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(self.p),'-f','null','-'],check=True)
def plot(g):
 im=Image.new('RGB',(512,512),'#0e1622');d=ImageDraw.Draw(im)
 def xy(x):return int(250+450*x[1]),int(460-450*x[0])
 for x in g.get('points',[]):d.point(xy(x),'#62b0ac')
 for a,b in g.get('exclusions',[]):d.rectangle([xy([b[0],a[1]]),xy([a[0],b[1]])],outline='orange')
 for label,color in [('candidate','yellow'),('accepted','lime')]:
  w=g.get(label,[])
  if len(w)>1:d.line([xy(x) for x in w],color,2)
 if 'target' in g:d.ellipse([j+k for k in (-4,4) for j in xy(g['target'])],fill='red')
 d.text((6,4),f"Cached RGB-D step {g.get('stamp','-')} | teal geometry | orange TCP exclusion",fill='white')
 d.text((6,20),'yellow candidate | green accepted | red arrival',fill='white')
 return im
def run(i,p):
 c=json.loads(Path('configs.json').read_text())[i];e=None;t=0;videos=[];graph={};last=None;notes=[];obs=[]
 result=dict(**c,version=v,steps=0,status='invalid',code_hash=Path('manifest').read_text(),environment=json.loads(Path('environment.json').read_text()),initialization_steps=0)
 def guard():
  if time.time()>=end or (ROOT/'STOP').exists():raise Finish('developer_stopped')
 def note(stage,**kw):
  notes.append(dict(step=t,stage=stage,**kw));print(t,stage,kw,flush=True);status(i,t,stage)
 def capture(stage):
  nonlocal last
  a=observe(c,e,o,t)
  if t!=last:
   obs.append((t,stage,*[z for view in a for z in view]));last=t
  return a
 def robot():
  b=d.robots[0];ctrl=b.controller
  return dict(q=b._joint_positions.copy(),base=b.base_pos.copy(),tcp=ctrl.ee_pos.copy()-b.base_pos,R=ctrl.ee_ori_mat.copy(),width=float(np.abs(o['robot0_gripper_qpos']).sum()),gain=np.array(ctrl.output_max),step=t)
 def record():
  videos[0].put(noisy(c,o[cams[0]+'_image'],t)[::-1])
  if planning:videos[1].put(plot(graph))
 def step(action):
  nonlocal t,o
  guard()
  if t>=600:raise Finish('budget')
  assert np.isfinite(action).all() and np.abs(action).max()<=1
  o,_,done,_=e.step(action);t+=1
  trace.write(json.dumps(dict(**robot(),action=action),default=lambda x:x.tolist())+'\n')
  record()
  if t%5==0:status(i,t,notes[-1]['stage'] if notes else 'moving')
  if done:raise Finish('violation' if e.violated else 'goal')
  if t>=600:raise Finish('budget')
 try:
  guard();status(i,0,'initializing')
  c,e,o=create(i);d=e.native.env;result.update(c,initialization_steps=20,layout_hash=digest(d.sim.data.qpos),appearance_hash=digest(d.sim.model.tex_data,d.sim.model.light_diffuse))
  missing=validate(d)
  if missing or any(x['violated'] for x in evaluate_all_constraints(d)) or e.native.check_success():raise ValueError('invalid initial support or contact '+str(missing))
  result['initialization']='validated'
  videos.append(Video(p/'external.mp4',N))
  if planning:videos.append(Video(p/'planning.mp4',512))
  record();e.recording=True
  reset(0)
  result['robot_start']=robot()
  result['observation_hashes']=[digest(*u) for u in observe(c,e,o,0)]
  with (p/'trace.jsonl').open('w',buffering=1) as trace:
   reason=policy.execute(robot,step,capture,note,graph)
   raise Finish(reason or 'policy_stop')
 except Finish as ex:
  reason=str(ex);result.update(status='developer_stopped' if reason=='developer_stopped' else ('success' if reason=='goal' else 'failed'),reason=reason)
 except Exception as ex:
  traceback.print_exc();result.update(reason=repr(ex))
 finally:
  result.update(steps=t)
  if e:
   result['native_safe_success']=e.raw_goal_seen and not any(any(r['native_violated'] for r in s['constraints']) for s in e.samples)
   result.update(native_goal=e.raw_goal_seen,native_violation=any(any(r['native_violated'] for r in s['constraints']) for s in e.samples),native_cost_steps=[s['control_step'] for s in e.samples if s['native_cost']],violation=e.violated,first_violation=e.first_violation,safe_success=e.raw_goal_seen and not e.violated)
   if videos:capture('end')
   e.close()
  try:
   for x in videos:x.close()
  except Exception as ex:result.update(status='invalid',reason=repr(ex))
  dump(p/'policy_report.json',notes)
  np.savez_compressed(p/'observations.npz',**{f't{r[0]}_{k}':v for r in obs for k,v in zip(['stage','rgb','depth','K','T','wrist','wdepth','wK','wT'],r[1:])})
  dump(p/'outcome.json',{k:result.get(k) for k in ('steps','status','reason','native_goal','native_violation','safe_success','violation')})
  dump(p/'evaluation.json',result)
for i in ids:
 if time.time()>=end or (ROOT/'STOP').exists():break
 p=folder/f'state_{i}';p.mkdir(exist_ok=True)
 if (p/'evaluation.json').exists():
  prev=json.loads((p/'evaluation.json').read_text())
  if prev['status']!='invalid':continue
  with open('technical_retries.jsonl','a') as h:h.write(json.dumps(dict(i=i,steps=prev['steps'],reason=prev['reason']))+'\n')
  for f in p.glob('*'):
   if f.is_file():f.unlink()
 with (p/'run.log').open('a') as log:
  import contextlib
  with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):run(i,p)
 status()
 if json.loads((p/'evaluation.json').read_text())['status']=='invalid':break
status()
