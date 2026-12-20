from host import *
import subprocess,cv2,traceback,imageio_ffmpeg as ff
from policy import policy
deadline=__import__('datetime').datetime.fromisoformat(json.load(open('assignment.json'))['deadline_utc']).timestamp()
i=int(sys.argv[1])
version=Path(__file__).resolve().parent.parent.name
out=Path(version)/'series'/('B0' if version=='baseline' else 'C1')/'development'/f'state_{i}'
def dump(file,obj):
 p=out/file
 t=p.with_suffix('.new')
 t.write_text(json.dumps(obj,indent=2,default=lambda x:x.item()))
 t.replace(p)
def video(name,size):
 w=ff.write_frames(str(out/name),size,fps=20,codec='libx264',pix_fmt_out='yuv420p',output_params=['-movflags','+faststart'])
 next(w);return w
def verify(name):
 subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(out/name),'-f','null','-'],check=True)
 data=(out/name).read_bytes()
 assert 0<data.index(b'moov')<data.index(b'mdat')
def tcp(q):
 t=np.eye(4)
 for x,z,al,ang in zip([0,0,0,.0825,-.0825,0,.088,0],[.333,0,.316,0,.384,0,0,.107+.0934],[0,-1,1,1,-1,1,1,0],list(q)+[-np.pi/4]):
  d=np.eye(4);d[0,3]=x
  d[:3,:3]=Rotation.from_euler('XZ',[al*np.pi/2,ang]).as_matrix()
  d[:3,3]+=z*d[:3,2];t=t@d
 return t[:3,3]
def record(world,excluded,p,dest,traj,phase):
 global canvas
 np.savez_compressed(out/('route_'+phase),accepted=world,excluded=excluded,target=dest,route=[] if traj is None else traj,observation_step=0,plan_step=count)
 if not pv:return
 canvas=np.zeros((640,640,3),np.uint8)
 def uv(x):return np.rint(320+500*np.c_[x[:,1],x[:,0]-.5-.35*x[:,2]]).astype(int).clip(0,639)
 for xyz,color in [(world,[56,108,146]),(excluded,[230,99,33]),(p,[245,223,120])]:
  u,v=uv(xyz).T;canvas[v,u]=color
 if traj is not None:cv2.polylines(canvas,[uv(np.array([tcp(q) for q in traj]))],False,(80,255,188),2)
 cv2.circle(canvas,tuple(uv((dest-[0,0,.0934])[None])[0]),6,(255,255,255),2)
 for idx,txt in enumerate([phase+'  '+('accepted TCP route' if traj is not None else 'rejected candidate'),'cached cloud t=0   orange: contact exclusion','no independent TCP exclusion   white: arrival']):
  cv2.putText(canvas,txt,(12,22+idx*23),0,.51,(255,255,255),1,cv2.LINE_AA)
def frame(a):
 w.send(np.ascontiguousarray(a['rgb0']))
 if pv:
  buf=canvas.copy();cv2.putText(buf,'control step '+str(count),(12,620),0,.6,(255,255,255),1);pv.send(buf)
def selfstate():
 r=h._raw_observation
 return dict(q=r['robot0_joint_pos'].copy(),grip=r['robot0_gripper_qpos'].copy())
cfg=json.load(open('cases.json'))[i]
cfg.update(planner_seed=42,torch_seed=42,pythonhashseed=0,dependency_manifest="environment.txt",filter_config="policy_report.json",model_ids=["SAM3 sam3.pt","GroundingDINO base 12bdfa3120f3e7ec7b434d90674b3396eccf88eb"])
cfg.update(version=version,code=json.load(open(version+'/manifest.json')),scoring='contactfix-v2',limit=600)
count=0;h=w=pv=None
report={'semantics':Path('findings.md').read_text(),'filter':dict(depth=[.04,2],flying=.25,bilateral=None,robot=.016,mapper=.006,planner=.008)}
result='invalid';reason='initialization_error'
try:
 h,c=init(i);cfg.update(c);e=h._env
 assert c['stable'] and all(c['initial_support'].values()),'unstable initialization'
 assert not e.native.check_success()
 reason='technical'
 a=packet(h)
 np.savez_compressed(out/'observation_0',**a)
 env=os.environ.copy();env['PYTHONPATH']=env['ASPIRE_REPO']+'/src'
 subprocess.run([env['ASPIRE_REPO']+'/.venv-curobo/bin/python',str(Path(__file__).with_name('mapping.py')),str(out/'observation_0.npz'),str(out/'filtered.npz')],env=env,check=True,timeout=160)
 filtered=np.load(out/'filtered.npz')
 w=video('external.mp4',(384,384))
 if '--planning-video' in sys.argv:pv=video('planning.mp4',(640,640))
 canvas=np.zeros((640,640,3),np.uint8)
 frame(a)
 g=policy(a,filtered,report,record)
 answer=None;prev=None
 with open(out/'trace.jsonl','w') as log:
  while count<600:
   if time.time()>=deadline or (out/'STOP').exists():
    result=reason='developer_stopped';break
   try:phase,u=g.send(answer)
   except StopIteration as ex:
    reason=ex.value;result='failed';break
   if phase!=prev:
    if count:np.savez_compressed(out/('observation_'+str(count)),**packet(h))
    prev=phase;dump('policy_report.json',report)
   if time.time()>=deadline:result=reason='developer_stopped';break
   h._raw_observation,_,done,_=e.step(u)
   count+=1
   answer=selfstate()
   frame(dict(rgb0=h._raw_observation['agentview_image'][::-1]))
   print(json.dumps(dict(n=count,phase=phase,q=answer['q'].tolist(),grip=answer['grip'].tolist(),action=u.tolist(),tcp=tcp(answer['q']).tolist())),file=log,flush=True)
   if count%10==0:print('step',count,phase,flush=True)
   if done:
    reason='safe_success' if e.check_success() else 'safety_violation'
    result='success' if e.check_success() else 'failed';break
  else:reason='step_limit';result='failed'
 if count:np.savez_compressed(out/('observation_'+str(count)),**packet(h))
 cfg.update(native_goal=e.raw_goal_seen,native_cost=any(bool(x['native_cost']) for x in e.samples),violation=e.violated,safe_success=e.check_success())
 assert len(e.samples)==count==e.ticks-25
 w.close();w=None;verify('external.mp4')
 if pv:pv.close();pv=None;verify('planning.mp4')
except Exception as ex:
 traceback.print_exc();result='invalid';reason+=str(ex)[:250]
finally:
 if w:w.close()
 if pv:pv.close()
 if h:h.close()
 outcome=dict(result=result,steps=count,termination=reason)
 dump('outcome.json',outcome);dump('policy_report.json',report);dump('evaluation.json',dict(cfg,**outcome))
 print(outcome,flush=True)

