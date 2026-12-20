import os,sys,json,time,subprocess as sp,traceback,hashlib,signal
from pathlib import Path
from initialization import *
from recording import video_rgb
from camera import observe
import imageio_ffmpeg
root=Path.cwd()
deadline=1797646628
from datetime import datetime
deadline=datetime.fromisoformat('2026-12-19T02:17:08+00:00').timestamp()
i=int(sys.argv[1]);out=Path(sys.argv[2]).resolve()
c=json.load(open('multi4.json'))[i]
def dump(name,x):
 path=out/name
 tmp=path.with_suffix('.part');tmp.write_text(json.dumps(x,indent=2,default=lambda a:a.tolist()));tmp.replace(path)
def write(t,phase):
 s=json.load(open('status.json'));s.update(elapsed_seconds=int(54000-deadline+time.time()),current=i,seed=c['seed'],current_step=t,phase=phase,remaining_seconds=max(0,int(deadline-time.time())))
 p=root/'status.tmp';p.write_text(json.dumps(s,indent=2));p.replace('status.json')
def respond(msg):
 child.stdin.write(json.dumps(msg,default=lambda a:a.tolist())+'\n');child.stdin.flush()
def cmd_stop(sig,frame):raise InterruptedError('developer_stopped')
signal.signal(signal.SIGTERM,cmd_stop)
def add_monitor(e):
 d=e.native.env;sim=d.sim;m=sim.model
 ids=lambda name:{m.geom_name2id(n) for n in d.get_object(name).contact_geoms}
 added={i:n for n in c['environment']['added'] for i in ids(n+'_1')}
 sources={i:n for n in ['cream_cheese_1','alphabet_soup_1'] for i in ids(n)}
 sources.update({k:'robot' for k in range(m.ngeom) if m.geom_group[k]==0 and any(z in (m.geom_id2name(k) or '') for z in ('robot','gripper'))})
 original=sim.step
 def monitor():
  original()
  for pair in sim.data.contact[:sim.data.ncon]:
   for a,b in [(pair.geom1,pair.geom2),(pair.geom2,pair.geom1)]:
    if a in added and b in sources:extra.setdefault(sources[b]+'->'+added[a],e.physics_substep)
 sim.step=monitor
def video():
 return sp.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','384x384','-r','20','-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'external.mp4')],stdin=sp.PIPE)
extra={};t=0;reason='technical';e=child=vid=None;ev=dict(c,task='obstacle_avoidance_L0:3',official='19ec8df23eedfbb9265bafd3e56495fcebfcfcd0',snapshot=json.load(open(Path(__file__).with_name('version.json'))),controller='OSC_POSE 20Hz',contact='contactfix-v2',limit=600)
try:
 write(0,'initialization')
 e,o,init=initialize(c);ev['initialization']=init
 if not init['valid']:reason='invalid_initialization';raise RuntimeError(reason)
 e.install_contact_monitor();e.recording=True;add_monitor(e)
 vid=video();vid.stdin.write(noisy(c,o,'agentview',0).tobytes())
 write(0,'perception')
 child=sp.Popen([os.environ['CU'],'-u',str(Path(__file__).with_name('policy.py').resolve())]+sys.argv[3:],cwd=out,stdin=sp.PIPE,stdout=sp.PIPE,text=True,start_new_session=True)
 trace=open(out/'trace.jsonl','w',buffering=1)
 def state():
  return dict(t=t,q=o['robot0_joint_pos'],tcp=o['robot0_eef_pos']-e.native.env.sim.data.get_body_xpos('robot0_link0'),quat=o['robot0_eef_quat'],fingers=o['robot0_gripper_qpos'])
 for line in child.stdout:
  if not line.startswith('ACTION '):print(line.strip()[:600],flush=True);continue
  m=json.loads(line[7:])
  if time.time()>=deadline:raise InterruptedError('time_limit')
  if m['op']=='done':reason=m['reason'];break
  if m['op']=='observe':
   write(t,m['stage']);file='observation_%03d.npz'%t
   if not (out/file).exists():np.savez_compressed(out/file,**observe(e,c,o,t))
   respond(dict(state(),file=file));continue
  a=np.array(m['a']);assert a.shape==(7,) and np.isfinite(a).all() and abs(a).max()<=1
  o,reward,_,info=e.step(a);t+=1
  trace.write(json.dumps(dict(state(),a=a,stage=m['stage']),default=lambda a:a.tolist())+'\n')
  vid.stdin.write(video_rgb(c,o,t).tobytes())
  if t%5==0:write(t,m['stage'])
  if e.terminal or t==600:
   reason='violation' if e.violated else 'success' if e.raw_goal_seen else 'step_limit';break
  respond(state())
 else:raise RuntimeError('policy exited '+str(child.wait()))
except InterruptedError as ex:reason=str(ex)
except BaseException:traceback.print_exc()
finally:
 if child:
  child.stdin.close()
  try:child.wait(timeout=4)
  except sp.TimeoutExpired:pass
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:pass
 if vid:
  vid.stdin.close();ok=vid.wait()==0 and sp.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(out/'external.mp4'),'-f','null','-']).returncode==0
  ev['video_verified']=ok
  if not ok:reason='technical'
 if e:
  ev.update(goal=e.raw_goal_seen,violation=e.violated,first_violation=e.first_violation,physics_samples=e.physics_substep,native_costs=[s['native_cost'] for s in e.samples],native_boundary_flags=[s['control_step'] for s in e.samples if any(x['native_violated'] for x in s['constraints'])],added_contact_diagnostic=extra)
  e.close()
 outcome=dict(reason=reason,steps=t,success=reason=='success',extended_safe_success=reason=='success' and not extra)
 dump('outcome.json',outcome);dump('evaluation.json',dict(ev,**outcome));write(t,reason)
 print(outcome)
