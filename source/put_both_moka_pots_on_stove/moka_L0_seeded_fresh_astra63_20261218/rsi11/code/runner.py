from host import *
import traceback,subprocess,imageio_ffmpeg as ff,cv2
from policy import run
base=root.parent;version=base.name
assert version=='baseline' or 1<=int(version[3:])<=20
index=int(sys.argv[1]);assert 0<=index<10 and (version!='baseline' or index==0)
folder=base/'series'/('B0' if version=='baseline' else 'C1')/'development'/f'state_{index}'
folder.mkdir(parents=True,exist_ok=True)
os.chdir(root.parent.parent)
deadline=1797648108
def save(p,obj):
 a=p.with_suffix('.part')
 a.write_text(json.dumps(obj,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
 a.replace(p)
def progress(status):
 info=dict(version=version,stage=status,current=index,seed=2026121801+index,current_steps=t,successful={},failed={},invalid={},untested=[],deadline_utc='2026-12-19T02:41:48Z',elapsed_seconds=int(time.time()-deadline+54000),remaining_seconds=int(deadline-time.time()),changes=(root/'notes.txt').read_text())
 for i in range(10):
  p=folder.parent/f'state_{i}'/'evaluation.json'
  if p.exists():
   a=json.loads(p.read_text());info[a['result']][str(i)]=a['steps']
  elif i!=index or status=='done':info['untested'].append(i)
 info['completed']=len(info['successful'])+len(info['failed'])
 save(Path('status.json'),info)
class End(Exception):pass
def video(name):
 return subprocess.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','320x320','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/name)],stdin=subprocess.PIPE)
def verify(v,name):
 v.stdin.close();assert v.wait()==0
 subprocess.run([ff.get_ffmpeg_exe(),'-loglevel','error','-xerror','-i',str(folder/name),'-f','null','-'],check=True)
def log(*a):
 print(t,*a,flush=True);report.append([t,*a])
def snap(cam='agentview'):
 a=observe(e,c,o,t,cam)
 if (t,cam) not in seen:
  np.savez_compressed(folder/f'observation_{t}_{cam}.npz',rgb=a[0],depth=a[1],intrinsics=a[2],pose=a[3],q=a[4])
  seen.add((t,cam))
 return a
def state():
 return t,o['robot0_joint_pos'].copy(),ctrl.ee_pos.copy()-origin,ctrl.ee_ori_mat.copy(),o['robot0_gripper_qpos'].copy()
def step(a):
 global o,t,native
 if time.time()>deadline-10:raise TimeoutError()
 o,reward,done,inf=e.step(np.asarray(a));t+=1
 native=native or any(inf['cost'].values())
 trace.write(json.dumps([t,np.asarray(a).tolist(),*[x.tolist() for x in state()[1:]],inf.get('cost')],default=str)+'\n')
 vid.stdin.write(noisy(c,o['agentview_image'],t,'agentview')[::-1].tobytes())
 if t%10==0:progress('running')
 if done or t>=600 or violations:raise End
def route(points,path,goal,accepted,cache,exclusions):
 if not pv:return
 canvas=np.zeros((320,320,3),np.uint8)
 def xy(p):return np.rint(np.array([150,285])-np.asarray(p)[...,[1,0]]*245).astype(int)
 for p in points:
  cv2.circle(canvas,tuple(xy(p)),1,(80,110,int(np.clip(100+p[2]*600,0,255))),-1)
 for p,r in exclusions:cv2.circle(canvas,tuple(xy(p)),int(245*r),(225,65,40),1)
 cv2.polylines(canvas,[xy(path)],False,(0,255,128) if accepted else (255,180,20),2)
 cv2.circle(canvas,tuple(xy(goal)),4,(255,255,255),2)
 cv2.putText(canvas,f't={t} map={cache} '+('accepted' if accepted else 'candidate'),(5,16),0,.45,(255,255,255))
 cv2.putText(canvas,'red: TCP exclusions',(5,310),0,.4,(255,100,60))
 for _ in range(12):pv.stdin.write(canvas.tobytes())
t=0;native=False;violations=[];report=[];seen=set();vid=pv=e=None
c=json.loads((root/'cases.json').read_text())[index];reason='technical';result='invalid'
progress('initialization')
try:
 assert time.time()<deadline-30
 e,c,o=make(index)
 d=e.native.env;s=d.sim;m=s.model
 ctrl=d.robots[0].controller;origin=s.data.get_body_xpos('robot0_base').copy()
 geom=lambda n:{m.geom_name2id(g) for g in d.get_object(n).contact_geoms}
 protected={g:n for n in extra for g in geom(n+'_1')}
 movers=geom('moka_pot_1')|geom('moka_pot_2')|{g for g in range(m.ngeom) if m.geom_group[g]==0 and any(k in (m.geom_id2name(g) or '') for k in ['robot','gripper'])}
 previous=s.step
 def monitor():
  previous()
  for z in s.data.contact[:s.data.ncon]:
   for a,b in [(z.geom1,z.geom2),(z.geom2,z.geom1)]:
    if a in protected and b in movers and not violations:violations.append([t+1,protected[a],m.geom_id2name(b)])
 s.step=monitor;e.recording=True
 trace=open(folder/'trace.jsonl','w',buffering=1)
 vid=video('external.mp4')
 if '--planning-video' in sys.argv:pv=video('planning.mp4')
 vid.stdin.write(snap()[0].tobytes())
 try:reason=run(state,step,snap,log,route)
 except End:reason='contact' if e.violated or violations else 'goal' if e.raw_goal_seen else 'budget'
 snap()
 result='successful' if e.check_success() and not violations else 'failed'
except Exception:
 traceback.print_exc()
finally:
 if vid:verify(vid,'external.mp4')
 if pv:verify(pv,'planning.mp4')
 c.update(version=version,result=result,steps=t,reason=reason,official_native_violation=native,raw_goal=e and e.raw_goal_seen,contactfix_v2=e and e.first_violation,additional_contacts=violations,protocol=json.loads((root/'protocol.json').read_text()))
 save(folder/'evaluation.json',c);save(folder/'outcome.json',dict(result=result,steps=t,reason=reason));save(folder/'policy_report.json',report)
 progress('done')
 if e:e.close()
 print(result,t,reason)
