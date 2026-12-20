from host import *
import traceback,time,signal,contextlib,imageio_ffmpeg,cv2
from multiprocessing import Pipe
from policy import solve,Failed
root=Path(__file__).resolve().parent
def js(obj):return json.dumps(obj,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),ensure_ascii=False)
def save(file,obj):Path(file).write_text(js(obj))
deadline=1797816975
assert time.strftime('%Y%m%d%H%M%S',time.localtime(deadline))=='20261221093615'
@contextlib.contextmanager
def workers():
 procs={}
 try:
  for k in ('sam','dino','cu'):
   a,b=Pipe()
   p=subprocess.Popen(['bash',str(root/'gpu.sh'),k,str(root/'worker.py'),k,str(b.fileno())],pass_fds=[b.fileno()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
   b.close();procs[k]=(a,p)
  def request(k,op,*args):
   a,p=procs[k];a.send((op,args))
   if not a.poll(480):raise TimeoutError(op)
   ok,y=a.recv()
   if not ok:raise RuntimeError(y)
   return y
  yield request
 finally:
  for a,p in procs.values():
   a.close()
   if p.poll() is None:p.terminate()
   try:p.wait(timeout=8)
   except subprocess.TimeoutExpired:p.kill();p.wait()
class Done(Exception):pass
class Film:
 def __init__(self,path,size):
  self.path=path
  self.gen=imageio_ffmpeg.write_frames(path,(size,size),fps=20,codec='libx264',pix_fmt_out='yuv420p',output_params=['-movflags','+faststart'],ffmpeg_log_level='error')
  self.gen.send(None)
 def add(self,im):self.gen.send(np.ascontiguousarray(im))
 def close(self):
  self.gen.close()
  subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-xerror','-i',self.path,'-f','null','-'],check=True)
  b=Path(self.path).read_bytes();assert b.find(b'moov')<b.find(b'mdat') and b'avc1' in b
def trial(i,svc):
 folder=root.parent/'series'/('B0' if root.parent.name=='baseline' else 'C1')/'development'/('state_'+str(i))
 folder.mkdir(parents=True,exist_ok=True);os.chdir(folder)
 with open('run.log','a',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
  ev=dict(rows[i],version=root.parent.name,manifest=h((root/'manifest').read_bytes()),initialization=None,status='invalid_initialization',policy_steps=0,control=dict(kp=300,damping=1,delta=.11),protocol=json.loads((root/'protocol.json').read_text()))
  e=None;films=[];report=[];trace=open('trace.jsonl','w',buffering=1)
  try:
   e,o,fp,init=setup(i);ev.update(initialization=init,status='invalid_technical')
   c=e.native.env.robots[0].controller
   c.kp[:]=300;c.kd[:]=2*np.sqrt(300);c.output_max[:]=.11;c.output_min[:]=-.11;c.action_scale=None
   e.install_contact_monitor();e.recording=True
   films.append(Film('external.mp4',ev['resolution']))
   if '--planning-video' in sys.argv:
    films.append(Film('planning.mp4',640))
    blank=np.zeros((640,640,3),np.uint8);cv2.putText(blank,'Waiting for first candidate', (10,32),0,.65,(255,255,255),1);films[1].add(blank)
   x=obs(e,o,i,0);films[0].add(x['rgb0'])
   ev['calibration']={k:x[k] for k in ('F0','T0','F1','T1')}
   Path('observations').mkdir(exist_ok=True)
   seen=set()
   def note(stage,record,snapshot=False):
    if snapshot and x['t'] not in seen:
     seen.add(x['t']);np.savez_compressed('observations/%03d.npz'%x['t'],**x)
    item=dict(t=x['t'],stage=stage,record=record)
    report.append(item);print(js(item),flush=True)
   def draw(cloud,route,target,accepted,cached):
    if len(films)<2:return
    im=np.zeros((640,640,3),np.uint8)
    def uv(p):return np.rint(np.c_[320+510*p[:,1],70+510*p[:,0]]).astype('int32')
    a=uv(cloud);v=np.all((a>=0)&(a<640),axis=1);im[a[v,1],a[v,0]]=np.clip(110+cloud[v,2:]*260,60,255)
    col=(70,255,140) if accepted else (250,160,50)
    if len(route):cv2.polylines(im,[uv(route)],False,col,2)
    cv2.circle(im,uv(target[None])[0],5,col,2)
    cv2.putText(im,'physical cloud t%d + wrist t%d | %s hand t%d'%(cached[0],cached[2],'accepted' if accepted else 'candidate',x['t']),(8,32),0,.55,col,1)
    for _ in range(12):films[1].add(im)
   def step(action,stage):
    nonlocal x
    if time.time()>deadline-10 or (root.parent/'STOP').exists():raise InterruptedError
    if x['t']>=600:raise Failed('budget')
    raw,_,done,_=e.step(action);ev['policy_steps']+=1
    x=obs(e,raw,i,ev['policy_steps']);films[0].add(x['rgb0'])
    print(js(dict(t=x['t'],stage=stage,action=action,q=x['q'],tcp=x['tcp'],fingers=x['fingers'])),file=trace)
    if done:raise Done
    return x
   note('initial',{},True)
   try:
    solve(x,step,note,svc,draw)
    raise Failed('goal unmet')
   except (Done,Failed,InterruptedError) as exc:
    ev.update(status='developer_stopped' if isinstance(exc,InterruptedError) else 'success' if e.check_success() else 'failure',reason='unsafe' if e.violated else 'safe_success' if e.check_success() else str(exc))
    note('end',ev['reason'],True)
  except Exception as err:
   traceback.print_exc();ev.update(error=str(err))
  finally:
   trace.close()
   if e is not None:
    ev.update(safe_success=e.check_success(),violation=e.violated,native_goal=e.raw_goal_seen,native_violation=any(any(s['native_cost'].values()) for s in e.samples),native_costs=[s['native_cost'] for s in e.samples],first_violation=e.first_violation)
    e.close()
   for f in films:
    try:f.close()
    except Exception:traceback.print_exc();ev.update(status='invalid_technical',error='video')
   save('evaluation.json',ev);save('outcome.json',{k:ev.get(k) for k in ['status','reason','policy_steps','safe_success','violation','native_goal','native_violation']});save('policy_report.json',report)
  return ev
if __name__=='__main__':
 for n in sys.argv[1:]:
   if n.startswith('--'):continue
   if time.time()>deadline-120 or (root.parent/'STOP').exists():break
   with workers() as svc:result=trial(int(n),svc)
   print(n,result['status'],result['policy_steps'],flush=True)
   if result['status'].startswith('invalid'):break
