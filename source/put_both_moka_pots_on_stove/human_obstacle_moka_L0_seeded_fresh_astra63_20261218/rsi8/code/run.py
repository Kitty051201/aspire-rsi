from verify import *
from policy import policy
from geom import fk
import subprocess,imageio_ffmpeg,cv2,traceback,time
def js(x):return np.asarray(x).tolist()
class Done(Exception):pass
def execute(i):
 c=json.loads(Path('cases.json').read_text())[i]
 c.update(controller='JOINT_POSITION',frequency=20,kp=300,delta=.18,warmup=5,repairs=[],protocol='contactfix-v2',version=Path.cwd().parent.name)
 out=Path('../series')/('B0' if c['version']=='baseline' else 'C1')/'development'/f'state_{i}'
 out.mkdir(parents=True,exist_ok=False)
 def save(k,v):(out/(k+'.json')).write_text(json.dumps(v,default=js,indent=1))
 t=0;events=[];videos={};e=None;reason='technical';cache={};snap={};phase=None
 def log(event,**kw):
  a=dict(t=t,event=event,**kw);events.append(a);print(json.dumps(a,default=js),flush=True)
 def video(k,a):
  if k not in videos:
   videos[k]=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-f','rawvideo','-s','384x384','-pix_fmt','rgb24','-r','20','-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(out/(k+'.mp4'))],stdin=subprocess.PIPE)
  videos[k].stdin.write(a.tobytes())
 def obs(wrist=False):
  if (t,wrist) not in cache:cache[t,wrist]=read(e,o,c,t,'robot0_eye_in_hand' if wrist else 'agentview')
  return cache[t,wrist]
 def evidence():
  x=obs();key=str(t)
  if key not in snap:snap[key]=np.dstack((x['rgb'],x['depth']*1000)).astype('uint16')
 def record(scene,w,pt,tcp,held,accepted):
  if '--planning-video' not in sys.argv:return
  a=np.zeros((384,384,3),np.uint8)
  for arr,col in [(scene,(80,100,100)),(w,(255,130,30)),(tcp,(50,255,80) if accepted else (150,150,200)),(pt[None],(255,0,50))]:
   ij=np.clip(np.round(arr[:,:2]*300+[20,192]).astype(int),0,383);a[ij[:,0],ij[:,1]]=col
  cv2.putText(a,('accepted' if accepted else 'candidate')+f' t={t} cloud@0 held={held}',(4,15),0,.43,(255,255,255))
  cv2.putText(a,'orange physical, route TCP',(4,370),0,.45,(255,255,255));video('plan',a)
 def step(q,g,name):
  nonlocal t,o,phase
  if name!=phase:evidence();phase=name
  action=np.r_[np.clip((q-o['robot0_joint_pos'])/.18,-1,1),g]
  o,_,done,_=e.step(action);t+=1;cache.clear()
  video('external',obs()['rgb'])
  trace.write(json.dumps(dict(t=t,name=name,action=action,q=o['robot0_joint_pos'],tcp=fk(o['robot0_joint_pos'][None])[0][0],grip=o['robot0_gripper_qpos']),default=js)+'\n')
  if done or t>=600:raise Done()
 try:
  trace=open(out/'trace.jsonl','w',buffering=1)
  e,o=create(c);c['initial']=fingerprint(c,e,o)
  ctrl=e.native.env.robots[0].controller
  ctrl.kp[:]=300;ctrl.kd[:]=2*np.sqrt(300);ctrl.output_max[:]=.18;ctrl.output_min[:]=-.18;ctrl.action_scale=None
  evidence();video('external',obs()['rgb'])
  reason=policy(obs,step,log,record)
 except Done:reason='budget' if t>=600 else 'terminal'
 except Exception:traceback.print_exc()
 finally:
  trace.close()
  if e:
   evidence();e.close()
   if e.violated:reason='safety'
   elif e.raw_goal_seen:reason='success'
   c.update(native_violation=any(any(r['native_violated'] for r in a['constraints']) for a in e.samples),native_cost_violation=any(any((a['native_cost'] or {}).values()) for a in e.samples),corrected_violation=e.violated,first_violation=e.first_violation,goal=e.raw_goal_seen)
  for k,p in videos.items():
   p.stdin.close();assert p.wait()==0
   subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(out/(k+'.mp4')),'-f','null','-'],check=True)
  np.savez_compressed(out/'observations.npz',**snap)
  c.update(steps=t,success=reason=='success',termination=reason)
  save('evaluation',c);save('outcome',dict(reason=reason,steps=t));save('policy_report',events);print(t,reason)
if __name__=='__main__':execute(int(sys.argv[1]))
