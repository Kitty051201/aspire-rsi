from host import *
import imageio_ffmpeg as ff,cv2,time,datetime,traceback
from PIL import Image
from policy import policy,Stop
root=Path.cwd().parent; version=Path.cwd().name
i=int(sys.argv[1]);assert 0<=i<10 and (i==0 or version!='baseline')
folder=Path('series')/('B0' if version=='baseline' else 'C1')/'development'/f'state_{i}'
cfg=json.load(open('cases.json'))[i]
job=json.load(open(root/'assignment.json'))
deadline=datetime.datetime.fromisoformat(job['deadline_utc']).timestamp()
def literal(x):return x.tolist() if hasattr(x,'tolist') else str(x)
def dump(p,x):
 tmp=p.with_suffix('.part');tmp.write_text(json.dumps(x,default=literal,indent=2));tmp.replace(p)
def status(state):
 job.update(status=state,current_version=version,case=i,steps=len(trace))
 job['evaluations']=[{k:x.get(k) for k in ['version','development_case_index','steps','termination']} for x in [json.load(open(p)) for p in root.glob('*/series/*/development/*/evaluation.json')]]
 dump(root/'status.json',job)
def writer(name):
 g=ff.write_frames(str(folder/(name+'.mp4')),(320,320),fps=20,codec='libx264',pix_fmt_out='yuv420p',output_params=['-movflags','+faststart','-threads','2']);g.send(None);return g
def picture(x):
 if not plans:return
 pic=np.zeros((320,320,3),np.uint8)
 for k,color in [('accepted',(80,140,200)),('exclusions',(235,100,75)),('candidate',(220,195,25)),('selected',(50,240,130)),('goal',(255,255,255))]:
  if k not in plans:continue
  xy=np.asarray(plans[k]).reshape(-1,3)
  for u,v in np.rint(np.c_[160+xy[:,1]*260,280-xy[:,0]*260]).astype(int):cv2.circle(pic,(u,v),4 if k=='goal' else 1,color,-1)
 cv2.putText(pic,f"cached {plans['t']} now {x} TCP exclusions:none",(3,16),0,.37,(255,255,255))
 cv2.putText(pic,"blue map red obstacles yellow proposal",(3,294),0,.42,(255,255,255))
 cv2.putText(pic,"green accepted white TCP goal",(3,311),0,.42,(255,255,255))
 pv.send(pic)
def observe():
 if not obs or obs[-1][0]!=len(trace):
  obs.append((len(trace),cams[0].rgb,cams[0].depth_m))
 return cams
def record(**x):
 if 'accepted' in x:plans.clear();plans.update(t=len(trace))
 plans.update(x)
def move(action,phase):
 global cams
 assert len(trace)<600 and not e.terminal and time.time()<deadline
 a._raw_observation=e.step(np.asarray(action))[0]
 trace.append(dict(action=action,phase=phase))
 cams=frame(a,cfg,len(trace));video.send(cams[0].rgb)
 if pv:picture(len(trace))
 state=a.get_robot_state()
 trace[-1].update(q=state.joint_positions['primary'],tcp=state.end_effector_poses['primary'].position,opening=state.gripper_positions['primary'])
 if len(trace)%10==0:status(phase)
 if e.terminal or len(trace)==600:raise Stop('budget')
 return state
trace=[];plans={};obs=[];report=[]
status('initialization')
ev=dict(cfg,version=version,official_task_ref=job['official_task_ref'],repairs=[],controller="JOINT_POSITION kp=180 critical damping after warmup",scoring='contactfix-v2',code={p.name:sha(p.read_bytes()) for p in Path.cwd().glob('*.py')},environment=json.load(open('environment.json')))
a=e=video=pv=None;reason='technical'
try:
 a,e,d=init(cfg)
 ev['initial']=evidence(a,e,d,cfg)
 assert all(x<.08 for x in ev['initial']['speed']) and not any(x['violated'] for x in ev['initial']['constraints']) and not e.check_success()
 cams=frame(a,cfg,0);observe()
 video=writer('external');video.send(cams[0].rgb)
 if '--planning-video' in sys.argv:pv=writer('planning')
 policy(a.get_robot_state(),observe,move,report,record)
 reason='incomplete'
except Stop as err:reason=str(err)
except Exception:traceback.print_exc()
finally:
 if video:
  observe();video.close()
  if pv:pv.close()
  cap=cv2.VideoCapture(str(folder/'external.mp4'));ev['decoded']=cap.read()[0];cap.release()
  np.savez_compressed(folder/'observations.npz',steps=[x[0] for x in obs],rgb=[x[1] for x in obs],depth=[x[2].astype('f') for x in obs])
 if e:
  ev.update(native_cost=[x['native_cost'] for x in e.samples if any((x['native_cost'] or {}).values())],native_goal=e.raw_goal_seen,violation=e.violated,first_violation=e.first_violation,safe_success=e.raw_goal_seen and not e.violated)
  if e.terminal:reason='violation' if e.violated else 'safe_success'
 if a:a.close()
 ev.update(termination=reason,steps=len(trace))
 for name,x in [('evaluation',ev),('outcome',dict(termination=reason,steps=len(trace))),('policy_report',report),('trace',trace)]:dump(folder/(name+'.json'),x)
 status(reason);print(reason,len(trace))
