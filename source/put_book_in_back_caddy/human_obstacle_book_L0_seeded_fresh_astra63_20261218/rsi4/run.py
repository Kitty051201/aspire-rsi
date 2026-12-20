from host import *
import policy,imageio_ffmpeg,subprocess,traceback,time
from PIL import ImageDraw
root=Path.cwd();version=Path(__file__).resolve().parent.name
i=int(sys.argv[1]);c=json.load(open('cases.json'))[i]
out=root/version/'series'/('B0' if version=='baseline' else 'C1')/'development'/('state_'+str(i))
out.mkdir(parents=True,exist_ok=True)
def write(path,x):
 tmp=path.with_suffix('.new');tmp.write_text(json.dumps(x,indent=2,default=lambda z:z.tolist()));tmp.replace(path)
def status(reason):
 cases={}
 for j in range(10):
  f=out.parent/('state_'+str(j))/'evaluation.json'
  cases[j]=json.load(open(f))['summary'] if f.exists() else 'untested'
 write(root/'status.json',dict(version=version,deadline=a['deadline_utc'],start=a['start_time_utc'],current=i,seed=c['seed'],steps=t,status=reason,cases=cases))
def video(file,size,fps):
 v=imageio_ffmpeg.write_frames(str(out/file),size,fps=fps,codec='libx264',pix_fmt_out='yuv420p',output_params=['-movflags','+faststart'],macro_block_size=1)
 v.send(None);return v
def verify(file):
 p=out/file
 assert p.read_bytes().find(b'moov')<p.read_bytes().find(b'mdat')
 subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(p),'-f','null','-'],check=True)
def report(event,**kw):
 print(event,kw,flush=True);reports.append(dict(event=event,**kw))
def snap(o,name):
 if o['t'] in shots:return
 shots.add(o['t']);im,z,T,f=o['agentview']
 np.savez_compressed(out/('observation_%03d_%s.npz'%(o['t'],name)),rgb=im,depth=z,T=T,f=f)
def plot(pts,target,route,step,name):
 if not pv:return
 canvas=Image.new('RGB',(960,512),'#10191b');draw=ImageDraw.Draw(canvas)
 for j in range(2):
  def uv(q):return (int(480*j+475*q[0]),int(290-450*q[1+j]))
  draw.point([uv(q) for q in pts],fill='#58bdad')
  if route is not None:draw.line([uv(q) for q in route],fill='orange',width=3)
  x,y=uv(target);draw.ellipse((x-4,y-4,x+4,y+4),fill='white')
 draw.text((8,462),'XY / XZ     RGB-D obstacle voxels cached t=0     TCP exclusion: none     target: white')
 draw.text((8,485),f't={step} {name} '+('candidate rejected' if route is None else 'accepted route: orange'))
 for _ in range(8):pv.send(np.asarray(canvas))
def step(action):
 global t,o
 if t>=600:raise policy.Stop('budget')
 if (root/'stop').exists():raise policy.Stop('developer_stopped')
 r,_,done,info=e.step(action);t+=1
 o=observe(e,r,c,t);v.send(o['agentview'][0])
 trace.write(json.dumps(dict(t=t,q=o['q'],tcp=o['tcp'],g=o['g'],action=action),default=lambda z:z.tolist())+'\n')
 if t%10==0:status('running')
 if done:raise policy.Stop('safety_violation' if e.violated else 'safe_success')
 return o
reports=[];shots=set();t=0;init={};e=None;v=pv=None;reason='technical';ok=False
status('initializing')
try:
 e,r,init=start(c)
 d=e.native.env
 ctl=d.robots[0].controller;ctl.kp[:]=300;ctl.kd[:]=2*np.sqrt(300)
 init['stable']=bool(np.max(abs(d.sim.data.qvel))<.5 and np.isfinite(d.sim.data.qpos).all())
 init['supported']={n:any(d.sim.model.geom_id2name(k) in d.get_object(n).contact_geoms for cnt in d.sim.data.contact[:d.sim.data.ncon] for k in [cnt.geom1,cnt.geom2]) for n in ('black_book_1','white_yellow_mug_1')}
 if not init['stable'] or not all(init['supported'].values()) or init['initial_goal'] or any(x['violated'] for x in init['initial_contacts']):raise policy.Stop('invalid_initialization')
 o=observe(e,r,c,0);snap(o,'start')
 v=video('external.mp4',(320,320),20);v.send(o['agentview'][0])
 if '--planning-video' in sys.argv:pv=video('planning.mp4',(960,512),4)
 with open(out/'trace.jsonl','w',buffering=1) as trace:policy.run(o,step,report,snap,plot)
except policy.Stop as ex:
 reason=str(ex);ok=reason not in ('invalid_initialization','developer_stopped')
except Exception:traceback.print_exc()
finally:
 if v:
  snap(o,'end');v.close();verify('external.mp4')
 if pv:
  pv.close()
  if (out/'planning.mp4').exists():verify('planning.mp4')
 samples=e.samples if e else []
 summary=dict(steps=t,reason=reason,valid=ok,success=reason=='safe_success',violation=bool(e and e.violated))
 record=dict(**c,summary=summary,version=version,initialization=init,scoring='contactfix-v2',native_cost=any(any(x['native_cost'].values()) for x in samples),native_cost_dict_nonempty=any(bool(x['native_cost']) for x in samples),native_violation=any(r['native_violated'] for x in samples for r in x['constraints']),raw_goal=bool(e and e.raw_goal_seen),first_violation=e.first_violation if e else None,kp=300,kd=2*np.sqrt(300),manifest=json.load(open(version+'/manifest.json')))
 write(out/'evaluation.json',record);write(out/'outcome.json',summary);write(out/'policy_report.json',reports)
 print(summary,flush=True);status(reason)
 if e:e.close()
 if not ok:sys.exit(2)
