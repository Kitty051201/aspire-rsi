from host import *
import traceback,subprocess,imageio_ffmpeg as ff,signal
from policy import Engine,Policy,Fail
idx=int(sys.argv[1]);version=sys.argv[2];out=Path(version)/'series'/('B0' if version=='baseline' else 'C1')/'development'/f'state_{idx}'
def convert(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 return str(x)
def save(name,x):
 p=out/(name+'.json')
 temp=p.with_suffix('.tmp');temp.write_text(json.dumps(x,default=convert,indent=2));temp.replace(p)
def public(h):
 o=h.obs;s=o.robot_state;q=s.joint_positions['primary']
 def camera(cam,rgb):
  return dict(rgb=rgb,K=cam.intrinsics,p=cam.camera_pose.position,r=cam.camera_pose.quaternion_wxyz,d=cam.depth_m)
 w=o.cameras['robot0_eye_in_hand']
 return dict(t=h.t,q=q,tcp=s.end_effector_poses['primary'].position,gap=.08*s.gripper_positions['primary'],front=camera(o.cameras['agentview'],h.rgb),wrist=camera(w,w.rgb))
def check(h):
 d=h.e.native.env
 sim=d.sim
 if not np.isfinite(sim.data.qpos).all() or h.e.native.check_success() or any(x['violated'] for x in evaluate_all_constraints(d)):raise RuntimeError('invalid start')
 for name in d.objects_dict:
  if name in d.obj_body_id and not np.isfinite(sim.data.body_xpos[d.obj_body_id[name]]).all():raise RuntimeError('bad placement')
 names=['can_of_soda__6_1','apple__1_1']
 missing=lambda:[n for n in names if not d.check_contact(d.get_object(n),'table_collision')]
 if missing():
  issue=missing()
  h.e.recording=False
  stable=0
  for extra in range(1,31):
   old=sim.data.body_xpos.copy()
   raw,_,_,_=h.e.step(np.r_[np.zeros(7),-1])
   speed=max(np.linalg.norm(sim.data.body_xpos[d.obj_body_id[n]]-old[d.obj_body_id[n]]) for n in names)
   stable=stable+1 if not missing() and speed<.001 else 0
   if stable>=2:break
  record['repairs'].append(dict(issue='missing table support',objects=issue,passive_steps=extra))
  record['warmup']+=extra
  if stable<2 or h.e.native.check_success() or any(x['violated'] for x in evaluate_all_constraints(d)):raise RuntimeError('persistent initialization defect')
  h.ad._raw_observation=raw
  h.obs=h.ad.get_observation();h.rgb=h.noise()
  h.e.recording=True
def writer(name,w):
 p=ff.write_frames(str(out/name),(w,w),fps=20,codec='libx264',pix_fmt_out='yuv420p',output_params=['-movflags','+faststart'],macro_block_size=1)
 p.send(None);return p
class End(Exception):pass
def stop(*args):raise End('developer_stopped')
signal.signal(signal.SIGTERM,stop)
events=[];seen=set();h=None;engine=None;video=None;trace=None;phase='initializing'
status='invalid';reason='technical';deadline=1797642864
import datetime
deadline=datetime.datetime.fromisoformat(json.load(open('assignment.json'))['deadline_utc']).timestamp()
if time.time()>=deadline or not 0<=idx<10 or (version=='baseline' and idx) or (version!='baseline' and not 1<=int(version[3:])<=20):raise SystemExit('budget')
cfg=json.load(open('cases.json'))[idx]
record=dict(cfg,version=version,code=sys.argv[3],repairs=[],preflight=Path('preflight.md').read_text())
def sparse():
 if h.t in seen:return
 seen.add(h.t)
 np.savez_compressed(out/f'observation_{h.t:03}.npz',**public(h)['front'],q=public(h)['q'],tcp=public(h)['tcp'])
def log(kind,**kw):
 global phase
 if kind=='map':
  np.savez_compressed(out/'observed_map.npz',**kw)
  return
 if kind=='accepted':phase=kw['phase']
 events.append(dict(t=h.t,event=kind,**kw))
 print(h.t,kind,{k:v for k,v in kw.items() if k!='route'},flush=True)
 if kind in ['arrive','close','hold_check']:sparse()
def act(action):
 if h.t>=600:raise End('budget')
 if time.time()>=deadline-12:raise End('developer_stopped')
 raw,_,done,info=h.e.step(action);h.t+=1
 h.ad._elapsed_steps=h.t;h.ad._raw_observation=raw
 h.obs=h.ad.get_observation();h.rgb=h.noise()
 video.send(h.rgb)
 obs=public(h)
 trace.write(json.dumps(dict(t=h.t,phase=phase,q=obs['q'],tcp=obs['tcp'],gap=obs['gap'],action=action),default=convert)+'\n')
 if done:raise End('contact' if h.e.violated else 'success')
 if h.t==600:raise End('budget')
 return obs
try:
 h=Host(idx);record['fingerprints']=h.fingerprints()
 check(h);record['initialization']='valid';record['post_check_fingerprints']=h.fingerprints()
 trace=open(out/'execution_trace.jsonl','w',buffering=1)
 video=writer('external.mp4',320);video.send(h.rgb)
 sparse()
 engine=Engine()
 Policy(public(h),act,log,engine).run()
except (End,Fail) as e:
 reason=str(e);status='success' if reason=='success' else 'developer_stopped' if reason=='developer_stopped' else 'failed'
except BaseException as e:
 traceback.print_exc();reason=repr(e)
finally:
 if h:
  sparse()
  record.update(steps=h.t,raw_goal=h.e.raw_goal_seen,violation=h.e.violated,first_violation=h.e.first_violation,native_violation=any(any(r['native_violated'] for r in x['constraints']) for x in h.e.samples),native_costs=[x['native_cost'] for x in h.e.samples if any((x['native_cost'] or {}).values())])
  h.ad.close()
 if trace:trace.close()
 if video:
  video.close()
  res=subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(out/'external.mp4'),'-f','null','-'])
  record['video_decoded']=res.returncode==0
  if res.returncode:status='invalid';reason='decoder'
 save('policy_report',events)
 record.update(status=status,termination=reason,safe_success=status=='success')
 save('outcome',{k:record.get(k) for k in ('steps','status','termination','safe_success','violation')})
 save('evaluation',record)
 print(status,reason)
 if engine:engine.close()
 if '--planning-video' in sys.argv and (out/'observed_map.npz').exists():
  from render import render
  render(out,events,writer)
