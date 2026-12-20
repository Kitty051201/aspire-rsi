import os,sys,json,time,hashlib,subprocess,traceback,contextlib
from pathlib import Path
import host as h,numpy as np,imageio_ffmpeg
from scipy.spatial.transform import Rotation
from services import Service
import policy
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
deadline=__import__('datetime').datetime.fromisoformat('2026-12-21T06:22:05+08:00').timestamp()
class Stop(Exception):pass
def dump(x):return json.dumps(x,default=lambda a:a.tolist() if hasattr(a,'tolist') else str(a))
def save(f,x):Path(f).write_text(dump(x))
def robot(e,o):
 s=e.native.env.sim
 b=s.data.get_body_xpos('robot0_base').copy()
 return (o['robot0_joint_pos'].copy(),o['robot0_eef_pos']-b,Rotation.from_quat(o['robot0_eef_quat']).as_matrix(),np.diff(o['robot0_gripper_qpos'])[0]*-1)
class Movie:
 def __init__(self,path):
  self.path=path
  self.p=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-s','320x320','-pix_fmt','rgb24','-r','20','-i','-','-threads','2','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
 def add(self,img):self.p.stdin.write(img.tobytes())
 def close(self):
  self.p.stdin.close()
  assert self.p.wait()==0
  subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(self.path),'-f','null','-'],check=True)
def episode(i,models,path):
 row=json.load(open('mapping.json'))[i]
 result=dict(row,steps=0,status='invalid_initialization',config=json.load(open('config.json')),code_sha256=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(ROOT.glob('*.py')))).hexdigest())
 videos=[];e=None;seen=set();ev=[];obslog=[];trace=open(path/'trace.jsonl','w',buffering=1)
 def note(*a):
  print(t,*a,flush=True);ev.append([t,*a])
 def record(label):
  img=cache[0];key=h.digest(img)
  if key not in seen and len(seen)<26:
   seen.add(key);h.Image.fromarray(img).save(path/f'observation_{t:03d}.png')
   obslog.append([t,label,key])
 t=0
 try:
  row,e,o,init=h.begin(i);result.update(initialization=init,status='technical_error')
  cache=h.capture(row,e,o,0,0)
  base=e.native.env.sim.data.get_body_xpos('robot0_base').copy()
  videos.append(Movie(path/'external.mp4'));videos[0].add(cache[0])
  if '--planning-video' in sys.argv:videos.append(Movie(path/'planning.mp4'))
  def observe(j=0):
   im,z,k,T=cache if j==0 else h.capture(row,e,o,t,1)
   X=T.copy();X[:3,3]-=base
   record('observe')
   return im.copy(),z.copy(),k.copy(),X
  def step(action,phase):
   nonlocal o,t,cache
   if time.time()>=deadline:raise Stop('developer_stopped')
   if t>=600:raise Stop('budget')
   assert action.shape==(7,) and np.isfinite(action).all()
   t+=1
   o,_,done,_=e.step(np.clip(action,-1,1))
   cache=h.capture(row,e,o,t,0)
   videos[0].add(cache[0])
   state=robot(e,o)
   trace.write(dump([t,phase,action,state])+'\n')
   if done:raise Stop('safety_violation' if e.violated else 'success')
   return state
  try:
   status=policy.solve(robot(e,o),observe,step,models,note,lambda img:videos[1].add(img) if len(videos)>1 else None)
  except Stop as ex:status=str(ex)
  record('final')
  result.update(status=status)
 except Exception as ex:
  traceback.print_exc();result.update(error=str(ex)[-900:])
 finally:
  trace.close()
  if e is not None:
   result.update(steps=t,raw_goal=e.raw_goal_seen,violation=e.violated,first_violation=h.bridge.compact_violation(e.first_violation),native_costs=[x['control_step'] for x in e.samples if (any(x['native_cost'].values()) if isinstance(x['native_cost'],dict) else bool(x['native_cost']))],native_predicate_steps=[x['control_step'] for x in e.samples if any(c['native_violated'] for c in x['constraints'])])
   e.close()
  for v in videos:
   try:v.close()
   except Exception as err:result.update(status='technical_error',error=str(err))
  result.update(safe_success=result['status']=='success')
  save(path/'policy_report.json',ev);save(path/'observations.json',obslog)
  save(path/'outcome.json',{k:result[k] for k in ['status','steps','safe_success']})
  save(path/'evaluation.json',result)
 return result['status']
if __name__=='__main__':
 models={}
 for arg in sys.argv[1:]:
  if not arg.isdigit():continue
  i=int(arg)
  assert 0<=i<10 and (ROOT.parent.name!='baseline' or i==0)
  path=ROOT.parent/'series'/('B0' if ROOT.parent.name=='baseline' else 'C1')/'development'/f'state_{i}'
  if time.time()>=deadline:break
  path.mkdir(parents=True,exist_ok=True)
  if (path/'evaluation.json').exists():raise RuntimeError('already tested')
  with open(path/'run.log','a',buffering=1) as log:
   os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
   if not models:models={k:Service(k) for k in ('curobo','sam','dino')}
   status=episode(i,models,path)
   print(status)
   for x in models.values():x.close()
   models={}
   if status in ('technical_error','invalid_initialization','developer_stopped'):break
 for x in models.values():x.close()


