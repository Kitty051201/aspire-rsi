from host import *
import policy,subprocess,time,traceback,imageio_ffmpeg,cv2
from datetime import datetime,timezone
version=sys.argv[1]
i=int(sys.argv[2])
base=D/version/'series'/('B0' if version=='baseline' else 'C1')/'development'
dest=base/f'state_{i}'
def dump(p,v):
 tmp=p.with_suffix('.new')
 tmp.write_text(json.dumps(v,indent=2,default=lambda x:x.tolist()))
 tmp.replace(p)
def status(phase,t):
 records={str(j):'untested' for j in range(10)}
 for p in base.glob('state_*/evaluation.json'):
  r=json.loads(p.read_text())
  records[str(r['development_case_index'])]=[r['termination'],r['steps']]
 dump(D/'status.json',dict(version=version,phase=phase,development_case_index=i,seed=a['seeds'][i],steps=t,cases=records,start_time_utc=a['start_time_utc'],deadline_utc=a['deadline_utc'],utc=datetime.now(timezone.utc).isoformat()))
class Terminal(Exception):pass
def video(name,n):
 return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{n}x{n}','-framerate','20','-i','-','-threads','2','-vcodec','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/name)],stdin=subprocess.PIPE)
def close(v):
 v.stdin.close();assert v.wait()==0
 subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-xerror','-i',v.args[-1],'-f','null','-'],check=True)
def main():
 t=0;phase='initialization';e=None;v=None;pv=None;reason='technical';events=[];last=None
 c=json.loads((D/'config.json').read_text())[i]
 status(phase,t)
 try:
  e,c,r=init(i)
  seed(0);e.install_contact_monitor();e.recording=True
  o=observe(e,c,r,t)
  v=video('external.mp4',N)
  if '--planning-video' in sys.argv:pv=video('planning.mp4',640)
  frame=np.zeros((640,640,3),np.uint8)
  def event(stage,obs,path,goal,accepted):
   events.append(dict(phase=stage,t=t,accepted=accepted,route=path,target=goal,obstacle_count=len(obs),map_step=0))
   if pv:
    frame[:]=0
    def pix(x):return ((np.array([.6,1])-x[...,1::-1])*510+15).astype('i')
    for u,w in pix(obs):
     if 0<=u<640 and 0<=w<640:frame[w,u]=[105,139,160]
    cv2.polylines(frame,[pix(path)],False,(54,234,146) if accepted else (245,186,58),3)
    cv2.circle(frame,tuple(pix(goal)),6,(240,100,100),2)
    cv2.putText(frame,stage+(' accepted' if accepted else ' candidate')+' map@0 plan@'+str(t),(10,30),0,.62,(255,255,255))
    if not accepted:pv.stdin.write(frame.tobytes())
  def record():
   nonlocal last
   v.stdin.write(o['ext']['rgb'].tobytes())
   if pv:pv.stdin.write(frame.tobytes())
   if last!=phase or e.terminal:
    np.savez_compressed(dest/f'observation_{t:03}.npz',rgb=o['ext']['rgb'],depth=o['ext']['dep'],K=o['ext']['K'],pose=o['ext']['pose'],q=o['q'],tcp=o['tcp'])
    last=phase
   if t%10==0:status(phase,t)
  record()
  trace=open(dest/'execution_trace.jsonl','w',buffering=1)
  def step(action,stage):
   nonlocal phase,t,o
   if t>=600:raise policy.Stop('budget')
   if datetime.now(timezone.utc)>=datetime.fromisoformat(a['deadline_utc']):raise policy.Stop('deadline')
   phase=stage
   raw,_,done,_=e.step(action);t+=1
   o=observe(e,c,raw,t)
   print(json.dumps(dict(t=t,phase=phase,action=action,q=o['q'],tcp=o['tcp'],grip=o['grip']),default=lambda x:x.tolist()),file=trace)
   record()
   if done:raise Terminal()
   return o
  phase='perception'
  policy.run(o,step,event)
  reason='task_incomplete'
 except Terminal:reason='safety_violation' if e.violated else 'safe_success'
 except policy.Stop as err:reason='developer_stopped' if str(err)=='deadline' else str(err)
 except Exception:
  traceback.print_exc()
  if phase=='initialization':reason='initialization_error'
 finally:
  if e:
   c.update(raw_goal=e.raw_goal_seen,native_cost=[x['native_cost'] for x in e.samples if any((x['native_cost'] or {}).values())],first_violation=e.first_violation,violation=e.violated,scoring='contactfix-v2')
   e.close()
  for vid in (v,pv):
   if vid:close(vid)
  out=dict(steps=t,phase=phase,termination=reason,safe_success=reason=='safe_success',version=version)
  dump(dest/'outcome.json',out)
  dump(dest/'policy_report.json',dict(**out,plans=events,task='Bowl on stove to plate. Robot and selected bowl must avoid entire hand/bottle assembly.',holding='wrist RGB-D near carried rim'))
  dump(dest/'evaluation.json',dict(**c,**out,manifest=json.loads((D/version/'manifest.json').read_text())))
  print(out);status('finished_case',t)
if __name__=='__main__':main()
