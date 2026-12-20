from host import *
from score import fixed_goal,dual
import policy,imageio_ffmpeg,subprocess,traceback
version=local.parent.name
dev=local.parent/'series'/('B0' if version.startswith('baseline') else 'C1')/'development'
cases=json.load(open(local/'cases.json'))
start=meta['start_time_utc'];end=meta['deadline_utc']
def status(i,n):
 records=[json.load(open(p)) for p in dev.glob('state_*/evaluation.json')]
 cats={k:{str(r['development_case_index']):r['steps'] for r in records if r['status']==k} for k in ['success','failed','invalid','developer_stopped']}
 now=datetime.now(timezone.utc)
 dump(root/'status.json',dict(version=version,current_case=i,seed=cases[i]['seed'] if i!=None else None,steps=n,completed=len(records),total=10,untested=[j for j in range(10) if j!=i and not any(str(j) in v for v in cats.values())],**cats,start_time_utc=start,deadline_utc=end,updated=now.isoformat(),remaining_seconds=(datetime.fromisoformat(end)-now).total_seconds()))
def writer(p):
 return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','384x384','-r','20','-i','-','-vcodec','libx264','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(p)],stdin=subprocess.PIPE)
class Stop(Exception):pass
def execute(i):
 c=cases[i];out=dev/f'state_{i}';n=0;status(i,n);e=None;videos=[];events=[];a=None;observations={}
 trace=open(out/'execution_trace.jsonl','w')
 record=dict(**c,version=version,environment=json.load(open(local/'environment.json')),status='invalid',steps=0,snapshot=digest(b''.join(f.read_bytes() for f in sorted(local.glob('*')) if f.is_file())))
 def log(event,**kw):events.append(dict(step=n,event=event,**kw))
 def step(cmd,tag):
  nonlocal n,a
  if n>=600:raise Stop('budget')
  if datetime.now(timezone.utc)>=datetime.fromisoformat(end):raise Stop('developer_stopped')
  o,_,done,_=e.step(cmd);n+=1
  a=observe(e,o,c,n);video.stdin.write(a['rgb'].tobytes())
  if planning:planning.stdin.write(render(events,n).tobytes())
  trace.write(json.dumps(dict(step=n,stage=tag,cmd=cmd,q=a['q'],pads=a['pads'],grip=a['grip']),default=lambda a:a.tolist())+'\n')
  if n%10==0:status(i,n);trace.flush()
  done=e.violated or fixed_goal(e)
  if tag!=step.tag or done:observations[n]=a
  step.tag=tag
  if done:raise Stop('safety_violation' if e.violated else 'safe_success')
  return a
 step.tag=''
 try:
  e,o,init=reset(c);record['initialization']=init
  a=observe(e,o,c,0);observations[0]=a
  video=writer(out/'external.mp4');videos.append(video);video.stdin.write(a['rgb'].tobytes())
  planning=None
  if '--planning-video' in sys.argv:planning=writer(out/'planning.mp4');videos.append(planning)
  random.seed(0);np.random.seed(0)
  try:reason=policy.run(a,step,log)
  except Stop as ex:reason=str(ex)
  observations[n]=a
  for v in videos:v.stdin.close();assert v.wait()==0
  videos.clear()
  reader=imageio_ffmpeg.read_frames(str(out/'external.mp4'));next(reader);assert sum(1 for x in reader)==n+1
  np.savez_compressed(out/'observations.npz',**{f's{j}_{k}':v for j,obs in observations.items() for k,v in obs.items()})
  record.update(termination=reason,status='developer_stopped' if reason=='developer_stopped' else 'success' if fixed_goal(e) and not e.violated else 'failed',native_success=e.raw_goal_seen,violation=e.violated,safe_success=fixed_goal(e) and not e.violated,steps=n,**dual(e))
 except Exception as ex:
  traceback.print_exc();record.update(steps=n,termination=str(ex))
 finally:
  trace.close()
  for v in videos:v.stdin.close();v.wait()
  dump(out/'policy_report.json',events);dump(out/'evaluation.json',record);dump(out/'outcome.json',{k:record[k] for k in ['status','steps','termination']});status(None,n)
  if e:e.close()
 print(record['status'],n,record['termination'])
 if record['status']=='invalid':sys.exit(2)
def render(events,n):
 canvas=np.zeros((384,384,3),np.uint8)
 def pix(v):return np.int32(np.array([190,260])+np.array(v)@np.array([[0,260],[320,0],[0,-260]])-[0,110])
 for ev in events:
  if ev['event']=='perception':
   for key,color in [('points',(120,140,160)),('cloud',(40,220,90)),('removed',(180,90,50))]:
    for xy in pix(ev[key]):cv2.circle(canvas,xy,1,color,-1)
   cv2.putText(canvas,'cached RGB-D step '+str(ev['step']),(8,20),0,.45,(240,240,240))
  if 'goal' in ev:cv2.circle(canvas,pix(ev['goal']),4,(255,225,0) if ev['event']=='candidate' else (0,255,255))
  if 'route' in ev:cv2.polylines(canvas,[pix(ev['route'])],False,(0,255,255),2)
 cv2.putText(canvas,'gray obstacles | green fork | orange cutout',(4,343),0,.42,(220,220,220))
 cv2.putText(canvas,'no separate TCP exclusion',(4,357),0,.42,(220,220,220))
 cv2.putText(canvas,'step %d | yellow candidate cyan accepted'%n,(4,372),0,.45,(220,220,220))
 return canvas
execute(int(sys.argv[1]))
