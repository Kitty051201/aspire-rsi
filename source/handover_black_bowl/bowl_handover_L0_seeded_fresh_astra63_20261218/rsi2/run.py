from host import *
import signal,datetime,traceback,imageio_ffmpeg,cv2
from tools_local import Services
import policy
root=Path(__file__).resolve().parents[1]
ver=Path(__file__).resolve().parent.name
n=0 if ver=='baseline' else int(ver[3:])
assert 0<=n<=20
cases=list(map(int,[a for a in sys.argv[1:] if a.isdigit()]))
assert cases and set(cases)<=set(range(10 if n else 1))
folder=root/ver/'series'/('C1' if n else 'B0')/'development'
deadline=datetime.datetime.fromisoformat(json.load(open(root/'assignment.json'))['deadline_utc']).timestamp()
def dump(f,obj):
 t=f.with_suffix('.partial');t.write_text(json.dumps(obj,default=lambda v:np.asarray(v).tolist(),indent=2));t.replace(f)
def status(i=None,k=0,phase='done'):
 st=dict(version=ver,current=i,seed=None if i is None else 2026121801+i,steps=k,phase=phase,success={},failure={},invalid={},developer_stopped={},untested=[],remaining_seconds=int(deadline-time.time()),changes=(root/ver/'notes.txt').read_text())
 for j in range(10):
  f=folder/f'state_{j}'/'evaluation.json'
  if f.exists():
   a=json.load(open(f));st[a['status']][j]=a['steps']
  elif j!=i:st['untested'].append(j)
 dump(root/'status.json',st)
class Video:
 def __init__(self,path,size=N):
  self.f=path
  self.v=imageio_ffmpeg.write_frames(str(path),(size,size),fps=20,codec='libx264',pix_fmt_out='yuv420p',output_params=['-movflags','+faststart','-threads','2'])
  self.v.send(None)
 def send(self,a):self.v.send(np.ascontiguousarray(a))
 def close(self):
  self.v.close()
  subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(self.f),'-f','null','-'],check=True)
class End(Exception):pass
class Robot:
 def __init__(self,e,o,p,path):
  self.e=e;self.o=o;self.p=p;self.d=path;self.k=0;self.i=p['development_case_index'];self.events=[];self.cache=set()
  self.video=Video(path/'external.mp4');self.video.send(rgb(o,cams[0],0,p))
  self.plan=Video(path/'planning.mp4',640) if '--planning-video' in sys.argv else None
  self.frame=np.zeros((640,640,3),np.uint8)
  if self.plan:self.plan.send(self.frame)
  self.tr=open(path/'trace.jsonl','w',buffering=1)
 def record(self,name,**kw):
  row=dict(stage=name,step=self.k,**kw);print(str({k:v for k,v in row.items() if k!="route"})[:1500],flush=True);self.events.append(row);dump(self.d/'policy_report.json',self.events)
 def draw(self,world,b,h,pts,goal,candidate=False):
  if not self.plan:return
  im=self.frame;im[:]=0
  def xy(p):return np.int32((p[:,[1,0]]+[.51,.03])*560)
  for a,c in [(world,(85,98,112)),(b,(245,196,50)),(h,(255,65,80))]:
   z=xy(a);z=z[(z.min(1)>=0)&(z.max(1)<640)]
   im[z[:,1],z[:,0]]=c
  cv2.polylines(im,[xy(pts)],False,(255,158,40) if candidate else (90,250,125),3);cv2.circle(im,xy(goal[None])[0],6,(255,255,255),2)
  cv2.putText(im,f'map t=0 | {"candidate" if candidate else "accepted"} t={self.k} | target white',(10,615),0,.6,(255,255,255))
  cv2.putText(im,'gray: scene | red: hand | yellow: bowl | no TCP zones',(8,585),0,.5,(255,255,255))
  if candidate:self.plan.send(im)
 def observe(self,tag,wrist=False):
  a=observe(self.e,self.o,self.k,self.p)
  if wrist:
   sim=self.e.native.env.sim;c=cams[1]
   a['rgb']=rgb(self.o,c,self.k,self.p);a['depth']=get_real_depth_map(sim,self.o[c+'_depth'].squeeze()[::-1].copy())
   a['K']=get_camera_intrinsic_matrix(sim,c,N,N);a['T']=get_camera_extrinsic_matrix(sim,c);a['T'][:3,3]-=self.e.native.env.robots[0].base_pos
  if (self.k,wrist) not in self.cache:
   np.savez_compressed(self.d/f'observation_{self.k:03d}_{tag}.npz',**a);self.cache.add((self.k,wrist))
  return a
 def step(self,u,stage):
  if self.k>=600:raise policy.Stop('budget')
  if time.time()>=deadline or (root/ver/'STOP').exists():raise End('developer_stopped')
  self.o,_,done,_=self.e.step(u);self.k+=1
  self.video.send(rgb(self.o,cams[0],self.k,self.p))
  if self.plan:self.plan.send(self.frame)
  a={k:self.o['robot0_'+v].copy() for k,v in zip(('q','x','quat','finger'),('joint_pos','eef_pos','eef_quat','gripper_qpos'))}
  a['x']-=self.e.native.env.robots[0].base_pos
  self.tr.write(json.dumps(dict(k=self.k,stage=stage,u=u,**a),default=lambda v:v.tolist())+'\n')
  if self.k%5==0:status(self.i,self.k,stage)
  if done:raise End('violation' if self.e.violated else 'goal')
  return a
def one(i):
 path=folder/f'state_{i}';path.mkdir(parents=True,exist_ok=True)
 if (path/'evaluation.json').exists():return
 log=open(path/'run.log','a',buffering=1);os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
 status(i,0,'init')
 p=json.load(open(root/'configs.json'))[i]
 result=dict(**p,status='invalid',steps=0,version=ver,manifest=json.load(open(root/ver/'manifest.json')))
 e=r=t=None
 try:
  e,o,fp=init(p)
  d=e.native.env
  result['fingerprint']=fp
  assert np.isfinite(d.sim.data.qpos).all() and not any(a['violated'] for a in evaluate_all_constraints(d)) and not e.native.check_success()
  if i<2:assert fp==json.load(open(root/'checks.json'))[i*2]
  support={}
  for name in d.objects_dict:
   if name=='left_hand_1':continue
   ids={d.sim.model.geom_name2id(g) for g in d.get_object(name).contact_geoms}
   support[name]=any((int(c.geom1) in ids) != (int(c.geom2) in ids) for c in d.sim.data.contact[:d.sim.data.ncon])
  print('support',support,flush=True);result['support']=support
  assert all(support.values()),'unstable initialization'
  result['layout_fingerprints']={name:hashlib.sha256(d.sim.data.body_xpos[idx].tobytes()).hexdigest()[:16] for name,idx in d.obj_body_id.items() if name in d.objects_dict or name in d.fixtures_dict}
  result['native_goal_rule']='On(target,left hand) via contact and z-order'
  result['calibration']={c:[get_camera_intrinsic_matrix(d.sim,c,N,N),get_camera_extrinsic_matrix(d.sim,c)] for c in cams}
  result['dependencies']=(root/'deps.txt').read_text()
  e.install_contact_monitor();e.recording=True
  r=Robot(e,o,p,path);r.record('start')
  status(i,0,'perception');t=Services()
  try:policy.run(r,t)
  except (End,policy.Stop) as ex:
   reason=str(ex);result.update(reason=reason,status='success' if reason=='goal' else 'developer_stopped' if reason=='developer_stopped' else 'failure')
  r.observe('end')
  result.update(raw_goal=e.raw_goal_seen,violation=e.violated,first_violation=e.first_violation,native_violation=any(any(c['native_violated'] for c in a['constraints']) for a in e.samples),scoring='contactfix-v2')
  r.tr.close();r.video.close()
  if r.plan:r.plan.close()
 except Exception as ex:
  traceback.print_exc();result.update(status='invalid',reason=repr(ex))
 finally:
  if t:t.close()
  if e:e.close()
  if r:result['steps']=r.k
  dump(path/'evaluation.json',result);dump(path/'outcome.json',{k:result[k] for k in ('steps','reason','status')});status()
 return result['status']
for i in cases:
 if time.time()>=deadline or (root/ver/'STOP').exists():break
 if one(i)=='invalid':break
