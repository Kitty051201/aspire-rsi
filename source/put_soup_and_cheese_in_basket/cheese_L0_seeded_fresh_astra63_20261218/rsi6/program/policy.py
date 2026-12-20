from vision import *
import time
np.random.seed(31)
report=open('policy_report.jsonl','w',buffering=1)
state={'t':0};grip=-1.;stage='initial'
def plain(x):return x.tolist() if hasattr(x,'tolist') else str(x)
def log(event,**data):
 report.write(json.dumps(dict(event=event,t=state['t'],stage=stage,**data),default=plain)+'\n')
def ask(op,**data):
 print('ACTION '+json.dumps(dict(op=op,stage=stage,**data),default=plain),flush=True)
 if op!='done':
  line=sys.stdin.readline()
  if not line:raise SystemExit()
  state.update(json.loads(line))
def observe():
 ask('observe')
 return np.load(state['file'])
def step(linear=np.zeros(3),angular=np.zeros(3)):
 ask('move',a=np.clip(np.r_[linear,angular,grip],-1.,1.))
def pause(n,value):
 global grip
 grip=value
 for _ in range(n):step()
def control(x,R):
 e=x-np.array(state['tcp']);r=(Rot.from_matrix(R)*Rot.from_quat(state['quat']).inv()).as_rotvec()
 step(np.clip(e,-.034,.034)/2,np.clip(r,-.20,.20)/2)
def render(points,exclusion,route,x,accepted,t):
 if '--planning-video' not in sys.argv:return
 from PIL import ImageDraw
 global frames
 im=Image.new('RGB',(768,512),'#101c26');draw=ImageDraw.Draw(im)
 def project(p):
  a,b,c=p;return int(380+570*b),int(350+240*(a-.52)-540*c)
 for pt in points:draw.point(project(pt),'#79a7b5')
 for pt in exclusion:draw.point(project(pt),'#ff9650')
 if len(route)>1:draw.line(list(map(project,route)),fill='#4deba9' if accepted else '#ffe360',width=3)
 u,v=project(x);draw.ellipse((u-5,v-5,u+5,v+5),outline='white',width=2)
 draw.text((14,14),f'cached obs t={t}   step={state["t"]}   {stage}   '+('accepted' if accepted else 'candidate'),fill='white')
 draw.text((14,35),'blue: physical exclusions  orange: allowed contact  white: TCP target',fill='white')
 if not frames:
  import imageio_ffmpeg
  frames=imageio_ffmpeg.write_frames('planning.mp4',(768,512),fps=3,codec='libx264',pix_fmt_out='yuv420p',output_params=['-movflags','+faststart'])
  next(frames)
 frames.send(np.array(im))
frames=None
class Stop(Exception):pass
def travel(name,target,orientations,holding=False,precision=.005):
 global stage
 stage=name
 if not isinstance(orientations,list):orientations=[orientations]
 q=np.array(state['q'])
 for R in orientations:
  try:route,rots,qs=plan(q,scene,target,R,offset)
  except api.HTTPException as ex:
   if ex.status_code!=422:raise
   log('rejected',reason=str(ex.detail)[:550],target=target)
   continue
  if name.startswith("grasp") and (np.linalg.norm(route[:,:2]-target[:2],axis=1).max()>.03 or np.max(np.linalg.norm(rots-R,axis=(1,2)))>.55):
   log('rejected',reason='wide grasp approach');continue
  render(scene,removed,route,target,False,0)
  if holding:
   # Sweep a conservative sampled RGB-D box along every planned hand pose.
   test=route[:,None,:]+(rots@payload.T).transpose(0,2,1)
   distance=cKDTree(scene).query(test.reshape(-1,3))[0].min()
   if distance<.008:
    log('payload blocked',distance=distance);continue
  log('route',start=state['tcp'],target=target,path=route[::4],R=R,held=holding)
  render(scene,removed,route,target,True,0)
  previous=route[0];pr=rots[0]
  for x,r in zip(route,rots):
   if np.linalg.norm(x-previous)<.016 and np.linalg.norm(pr-r)<.13:continue
   control(x,r);previous=x;pr=r
  for j in range(35):
   e=np.linalg.norm(target-state['tcp']);angle=(Rot.from_matrix(R)*Rot.from_quat(state['quat']).inv()).magnitude()
   if j>=3 and e<precision and angle<.04:break
   control(target,R)
  e=np.linalg.norm(target-state['tcp'])
  log('arrival',tcp=state['tcp'],error=e,angle=angle,fingers=state['fingers'])
  if e>precision+.008:raise Stop('arrival_error')
  return R
 raise Stop('no_feasible_route')
def orientation(yaw,tilt=0):
 return Rot.from_euler('z',yaw).as_matrix()@Rot.from_euler('y',-tilt).as_matrix()@np.diag([1.,-1.,-1.])
def policy():
 global stage,scene,removed,payload,offset
 assert not api._collision_disabled('panda')
 workers=[launch('DINO'),launch('SAM')]
 data=observe()
 xyz,R=fk(data['q']);offset=R[0].T@(data['tcp']-xyz[0])
 try:
  result,floor,points=perceive(data,workers,log,0)
 except ValueError as ex:raise Stop(str(ex))
 finally:
  for p in workers:p.stdin.close()
  for p in workers:p.wait()
 points=points[np.unique(np.round(points/.007),axis=0,return_index=True)[1]]
 basket=result['basket']
 for idx,key in enumerate(('soup','cheese')):
  stage='select_'+key
  obj=result[key];xy=obj['xy'];size=obj['size']
  z=floor+max(.013,size[2]*.55)
  pick=np.r_[xy,z]
  contact=(np.all(abs(points[:,:2]-xy)<size[:2]*.5+.012,axis=1)&(points[:,2]<obj['top']+.012))|((np.linalg.norm(points[:,:2]-xy,axis=1)<.105)&(points[:,2]<floor+.006))
  scene=points[~contact];removed=points[contact]
  log('map',kept=len(scene),allowed=len(removed),pick=pick)
  yaws=[0.,-.19,.19] if key=='soup' else [0.,.05,-.05]
  R=travel('approach_'+key,pick+[0,0,.103],[orientation(y,t) for t in ((.19,.27,0) if np.linalg.norm(xy)>.725 else (0,.16,.29)) for y in yaws])
  choices=[R,orientation(0,.16),orientation(0,.27)]
  if key=='soup':
   choices.extend(orientation(y,t) for t in (.22,.32,.10,0.) for y in (-.23,.19,-.37,.36))
  try:R=travel('grasp_'+key,pick,choices,precision=.0025)
  except Stop as ex:
   if str(ex)!='no_feasible_route' or key!='soup':raise
   z+=size[2]*.12;pick[2]=z
   R=travel('grasp_'+key,pick,choices,precision=.003)
  pause(15,1.)
  widths=np.maximum(size,.01)
  axes=[np.linspace(-w/2,w/2,max(3,int(w/.009)+1)) for w in widths]
  payload=(np.array(np.meshgrid(*axes)).reshape(3,-1).T+[0,0,floor+size[2]/2-z])@R
  height=max(basket['top']+.13,obj['top']+.15)
  travel('lift_'+key,np.r_[xy,height],R,True)
  snap=observe()
  p,st=filter_cloud(snap['depth1'],snap['K1'],snap['T1'],snap['q'])
  hand=(p-snap['tcp'])@Rot.from_quat(snap['quat']).as_matrix()
  patch=hand[np.linalg.norm(hand,axis=2)<np.linalg.norm(size)*.58]
  near=len(patch)
  span=np.ptp(np.percentile(patch,[5,95],axis=0),axis=0) if near else np.zeros(3)
  log('hold_rgbd',points=near,span=span,stats=st)
  if near<30 or np.linalg.norm(span)<np.linalg.norm(size)*.295:raise Stop('hold_unconfirmed')
  landing=basket['xy']+np.array([-.014,(-1 if idx==0 else 1)*basket['size'][1]*.19])
  via=np.r_[min(xy[0],landing[0])-.17,landing[1]*.55,height]
  # Route on the robot side of tall observations before approaching the destination.
  corridor=scene[(scene[:,2]>height-.075)&(scene[:,1]>min(xy[1],landing[1]))&(scene[:,1]<max(xy[1],landing[1]))&(scene[:,0]>.20)]
  if len(corridor):
   via[0]=min(via[0],max(.32,np.percentile(corridor[:,0],3)-.16))
  travel('withdraw_'+key,np.r_[via[0],xy[1],height],R,True)
  travel('detour_'+key,via,R,True)
  travel('align_'+key,np.r_[via[0],landing[1],height],R,True)
  rots=[orientation(.3,t) for t in (.36,.49,.62,.2)]
  high=np.r_[landing,max(height,basket['top']+size[2]+.05)]
  R=travel('transfer_'+key,high,rots,True)
  low=np.r_[landing,basket["top"]+np.linalg.norm(size)*.5+.042]
  travel('lower_'+key,low,R,True)
  pause(12,-1.)
  travel('retreat_'+key,high,R)
  if idx==0:
   travel("return_side",np.r_[via[0],landing[1],height],R)
   travel("return_turn",via,orientation(0.))
   travel("return_clear",np.r_[via[0],xy[1],height],orientation(0.))
  points=scene
 return 'attempts_complete'
try:reason=policy()
except Stop as ex:reason=str(ex)
finally:
 if frames:frames.close()
log('end',reason=reason)
ask('done',reason=reason)
