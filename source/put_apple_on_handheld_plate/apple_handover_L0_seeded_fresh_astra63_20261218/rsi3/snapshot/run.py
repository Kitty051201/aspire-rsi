from host import *
from policy import policy
import subprocess,cv2,time,datetime,imageio_ffmpeg
from dataclasses import replace
base=ROOT.parent.parent
version=ROOT.parent.name
i=int(sys.argv[1])
out=ROOT.parent/'series'/('B0' if version=='baseline' else 'C1')/'development'/f'state_{i}'
def default(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 return str(x)
def write(p,x):
 tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(x,indent=2,default=default));tmp.replace(p)
def status(stage,n=0):
 a=json.loads((base/'assignment.json').read_text())
 rows=[json.load(open(f)) for f in out.parent.glob('state_*/evaluation.json')]
 done={x['development_case_index']:x['steps'] for x in rows}
 a.update(version=version,status=stage,current=i,steps=n,completed=len(done),consumed=done,success=[x['development_case_index'] for x in rows if x['safe_success']],failed=[x['development_case_index'] for x in rows if not x['safe_success']],invalid=[],untested=[j for j in range(10) if j not in done],updated=datetime.datetime.now(datetime.timezone.utc).isoformat())
 write(base/'status.json',a)
def video(name,size):
 return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',size,'-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/name)],stdin=subprocess.PIPE)
class End(Exception):pass
def main():
 status('initializing')
 a,c=initialize(i);e=a.native_env
 stream=video('external.mp4','384x384')
 planning=video('planning.mp4','640x480') if '--planning-video' in sys.argv else None
 trace=open(out/'execution_trace.jsonl','w');report=[];obs=[];seen=set()
 def log(label,**kw):
  row=dict(event=label,step=len(e.samples),**kw)
  print(json.dumps({k:v for k,v in row.items() if k not in ['path','route']},default=default),flush=True);report.append(row)
 def view(world,route,goal,accepted,radius):
  if not planning:return
  frame=np.zeros((480,640,3),np.uint8)
  def xy(p):return np.int32(np.c_[320-p[:,1]*430,410-p[:,0]*270-p[:,2]*320])
  for pt in xy(world):cv2.circle(frame,tuple(pt),1,(70,124,175),-1)
  col=(43,222,150) if accepted else (255,170,65)
  cv2.polylines(frame,[xy(route)],False,col,2);cv2.circle(frame,tuple(xy(goal[None])[0]),5,(255,255,255),2)
  for j,t in enumerate(['RGB-D map cached step 0 / planning step '+str(len(e.samples)),'accepted' if accepted else 'candidate rejected','TCP clearance (configuration space) '+str(round(radius+.005,3) if radius else 'n/a')]):
   cv2.putText(frame,t,(10,20+20*j),0,.5,col,1,cv2.LINE_AA)
  for _ in range(20):planning.stdin.write(frame.tobytes())
 def get():return replace(a.get_observation(),task_context=None)
 def observe(label):
  o=get();cam=o.cameras['agentview'];key=digest(cam.rgb)
  if key not in seen:
   obs.append(dict(label=label,step=len(e.samples),rgb=cam.rgb,depth=cam.depth_m.astype(np.float32),K=cam.intrinsics,pos=cam.camera_pose.position,quat=cam.camera_pose.quaternion_wxyz))
   seen.add(key)
  return o
 def step(action,label):
  if time.time()>=datetime.datetime.fromisoformat('2026-12-19T14:23:57.820467+00:00').timestamp() or len(e.samples)>=600:raise End('budget')
  raw,_,done,info=e.step(action);a._raw_observation=raw;a._elapsed_steps+=1
  o=get();n=len(e.samples);s=o.robot_state
  stream.stdin.write(o.cameras['agentview'].rgb.tobytes())
  trace.write(json.dumps(dict(step=n,phase=label,action=action,q=s.joint_positions['primary'],tcp=s.end_effector_poses['primary'].position,opening=s.gripper_positions['primary'],score=e.samples[-1]),default=default)+'\n');trace.flush()
  if n%20==0:status(label,n)
  if done:raise End('violation' if e.violated else 'goal')
  if n==600:raise End('budget')
  return o
 try:
  stream.stdin.write(get().cameras['agentview'].rgb.tobytes())
  try:reason=policy(observe,step,log,view)
  except End as ex:reason=str(ex)
  observe('end')
 finally:
  trace.close()
  for v in (stream,planning):
   if v:v.stdin.close();assert v.wait()==0
  a.close()
 result=dict(steps=len(e.samples),termination=reason,success=e.raw_goal_seen,safe_success=e.raw_goal_seen and not e.violated,violation=e.violated,native_violation=any(r['native_violated'] for s in e.samples for r in s['constraints']),first_violation=e.first_violation)
 np.savez_compressed(out/'observations.npz',**{f'{i}_{k}':v for i,d in enumerate(obs) for k,v in d.items()})
 write(out/'policy_report.json',report)
 write(out/'outcome.json',result)
 write(out/'evaluation.json',dict(**c,**result,version=version,snapshot=json.load(open(ROOT/'manifest.json'))))
 print(result);status('completed_case',len(e.samples))
if __name__=='__main__':main()
