from host import *
import policy,subprocess,imageio_ffmpeg,datetime,traceback,argparse
P=argparse.ArgumentParser();P.add_argument('cases',nargs='+',type=int,choices=range(10));P.add_argument('--planning-video',action='store_true')
args=P.parse_args()
base=ROOT.parent;version=ROOT.name
d=ROOT/'series'/('B0' if version=='baseline' else 'C1')/'development'
d.mkdir(exist_ok=True,parents=True)
assign=json.load(open(base/'assignment.json'))
def utc():return datetime.datetime.now(datetime.timezone.utc)
deadline=datetime.datetime.fromisoformat(assign['deadline_utc'])
def save(path,data):
 tmp=path.with_suffix('.writing')
 tmp.write_text(json.dumps(data,indent=2,default=lambda x:np.asarray(x).tolist()));tmp.replace(path)
def update(i=None,n=0,phase='idle'):
 status={k:assign[k] for k in ['start_time_utc','deadline_utc']}
 status.update(version=version,current_case=i,seed=None if i is None else 2026121801+i,steps=n,phase=phase,utc=utc().isoformat(),success=[],failed=[],invalid=[],untested=[],consumed={})
 for j in range(10):
  f=d/f'state_{j}/evaluation.json'
  if f.exists():
   v=json.load(open(f));status[v['result']].append(j);status['consumed'][j]=v['steps']
  elif i!=j:status['untested'].append(j)
 save(base/'status.json',status)
class Stop(Exception):pass
ff=imageio_ffmpeg.get_ffmpeg_exe()
def video(name,w=320):
 return subprocess.Popen([ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{w}','-r','20','-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(name)],stdin=subprocess.PIPE)
def run(i,out):
 cfg=json.load(open(ROOT/'config.json'))[i];update(i,0,'reset')
 h=Host(cfg);reports=[];obs={};n=0;last=None
 v=video(out/'external.mp4');trace=open(out/'trace.jsonl','w',buffering=1)
 record=dict(**cfg,actual_planner_seed=42,recording="agentview RGB, H264 faststart",version=version,task='affordance_L0:1',result='invalid',provenance=json.load(open(ROOT/'manifest.json')))
 def evidence(o):
  for name,cam in o.cameras.items():
   for key in ['rgb','depth_m','intrinsics']:
    obs[f'{n}_{name}_{key}']=getattr(cam,key)
   obs[f'{n}_{name}_pose']=np.r_[cam.camera_pose.position,cam.camera_pose.quaternion_wxyz]
 def report(stage,row,data):
  reports.append(dict(stage=stage,step=n,**row));obs.update({stage+'_'+k:x for k,x in data.items()})
 def step(action,phase):
  nonlocal n,last,o
  if utc()>=deadline:raise Stop('developer_stopped')
  if last!=phase:
   if not phase.startswith('open'):evidence(o)
   last=phase;update(i,n,phase)
  raw,_,done,info=h.native_env.step(action);n+=1;h._elapsed_steps=n;h._raw_observation=raw;o=h.get_observation()
  v.stdin.write(o.cameras['agentview'].rgb.tobytes())
  q,pos=policy.state(o)
  trace.write(json.dumps(dict(n=n,stage=phase,q=q.tolist(),tcp=pos.tolist(),action=action.tolist(),grip=float(o.robot_state.gripper_positions['primary'])))+'\n')
  if n%10==1:update(i,n,phase)
  if done or n>=600:raise Stop('terminal' if done else 'budget')
  return o
 try:
  o=h.start();e=h.native_env;record['initialization']=h.init
  assert not e.native.check_success() and np.max(abs(e.sim.data.qvel[9:]))<2,'initial instability'
  evidence(o);v.stdin.write(o.cameras['agentview'].rgb.tobytes())
  try:reason=policy.execute(o,step,report)
  except Stop as exc:reason=str(exc)
  evidence(o)
  assert len(e.samples)==n
  success=e.raw_goal_seen and not e.violated
  record.update(result='success' if success else ('invalid' if reason=='developer_stopped' else 'failed'),reason=reason,native_goal=e.raw_goal_seen,native_costs=[x['native_cost'] for x in e.samples if x['native_cost']],violation=e.violated,safe_success=success)
 except Exception as exc:
  traceback.print_exc();record.update(result='invalid',reason=str(exc))
 finally:
  v.stdin.close();v.wait();trace.close();h.close()
  record['steps']=n
  if n and subprocess.call([ff,'-loglevel','error','-xerror','-i',str(out/'external.mp4'),'-f','null','-']):record.update(result='invalid',reason='decode')
  save(out/'policy_report.json',reports);np.savez_compressed(out/'observations.npz',**obs)
  if args.planning_video and len(reports)>1:
   from planning import movie
   movie(video,out,obs,reports)
  save(out/'outcome.json',{k:record[k] for k in ['result','steps','reason']})
  save(out/'evaluation.json',record);update()
 return record['result']
if version=='baseline':assert args.cases==[0]
for i in args.cases:
 if utc()>=deadline or (base/'pause_after_case').exists():break
 out=d/f'state_{i}';out.mkdir(exist_ok=True)
 if (out/'evaluation.json').exists() and json.load(open(out/'evaluation.json'))['result']!='invalid':continue
 with open(out/'run.log','a') as log:
  os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
  if run(i,out)=='invalid':break

