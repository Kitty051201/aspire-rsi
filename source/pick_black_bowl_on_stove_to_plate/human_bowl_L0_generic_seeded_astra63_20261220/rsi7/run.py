from smoke import *
import traceback,time,subprocess,imageio_ffmpeg as ff,shutil
from policy import solve,Finish
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,default=lambda a:a.tolist()))
def video(file):
 return subprocess.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-f','rawvideo','-s','320x320','-pix_fmt','rgb24','-r','20','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',file],stdin=subprocess.PIPE)
def main(i):
 row=json.load(open('cases.json'))[i]
 folder=Path('series')/('B0' if Path.cwd().name=='baseline' else 'C1')/'development'/('state_'+str(i))
 folder.mkdir(parents=True,exist_ok=True)
 results=dict(**row,steps=0,success=False,violation=False,termination='initialization_error',version=Path.cwd().name,config=json.load(open('config.json')))
 report=[];clients={};e=None;v=None;plan=None
 try:
  e,o,fp,init=initialize(row)
  results.update(initialization=init,fp=fp,termination='technical_error')
  e.install_contact_monitor();e.recording=True
  v=video(str(folder/'external.mp4'))
  if '--planning-video' in sys.argv:plan=video(str(folder/'planning.mp4'))
  x=rgb(row,o,0);v.stdin.write(x.tobytes())
  trace=open(folder/'trace.jsonl','w')
  obs={}
  def read():return state(e,o)[:4]
  def step(a,stage):
   nonlocal o,x
   o,_,done,info=e.step(a.tolist())
   t=len(e.samples);results['steps']=t
   x=rgb(row,o,t);v.stdin.write(x.tobytes())
   q,p,R,g=read()
   trace.write(json.dumps(dict(step=t,stage=stage,action=a.tolist(),q=q.tolist(),p=p.tolist(),g=g.tolist()))+'\n');trace.flush()
   if t%20==0:print(stage,t,p,g,flush=True)
   if done or t>=600:raise Finish('terminal' if done else 'budget')
  def observe(k=0):
   t=len(e.samples);key='t%d_c%d'%(t,k)
   im=x if not k else rgb(row,o,t,k)
   d,K,T=cam(e,o,k)
   if key not in obs:obs[key]=im;obs[key+'_depth']=d;obs[key+'_K']=K;obs[key+'_T']=T
   return im,d,K,T,t
  def call(name,data):
   if name not in clients:clients[name]=Client(name)
   return clients[name](data)
  def note(*args):
   print(*args,flush=True);report.append([len(e.samples),*args])
  try:solve(read,step,observe,call,note,plan)
  except Finish as stop:results['termination']=str(stop)
  finally:
   trace.close();observe();np.savez_compressed(folder/'observations.npz',**obs)
 except Exception:
  traceback.print_exc()
 finally:
  if e is not None:
   results.update(steps=len(e.samples),native_costs=[r['native_cost'] for r in e.samples],raw_goal=e.raw_goal_seen,violation=e.violated,first_violation=e.first_violation,success=e.raw_goal_seen and not e.violated)
   if e.terminal:results['termination']='safety_violation' if e.violated else 'safe_success'
   e.close()
  for f in (v,plan):
   if f:
    f.stdin.close();f.wait()
    if subprocess.call([ff.get_ffmpeg_exe(),'-loglevel','error','-xerror','-i',f.args[-1],'-f','null','-']):results.update(success=False,termination='video_error')
  save(folder/'evaluation.json',results);save(folder/'policy_report.json',report)
  save(folder/'outcome.json',{k:results[k] for k in ['steps','success','violation','termination']})
  for c in clients.values():c.close()
if __name__=='__main__':main(int(sys.argv[1]))
