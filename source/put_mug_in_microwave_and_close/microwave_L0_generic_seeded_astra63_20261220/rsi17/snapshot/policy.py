import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
norm=np.linalg.norm
Z=np.array([0.,0.,1.])
def unit(v):return v/max(norm(v),1e-9)
def yaw(a):return Rot.from_rotvec(Z*a).as_matrix()@np.diag([1.,-1.,-1.])
def estimate(im,d,K,T,sa,di,note,need=True):
 yy,xx=np.indices(d.shape)
 cloud=np.stack([xx+.5,yy+.5,np.ones_like(d)],axis=-1)@np.linalg.inv(K).T*d[:,:,None]@T[:3,:3].T+T[:3,3]
 boxes=di(im)
 sam=sa(im,['mug','microwave oven','microwave door'])
 note('perception',boxes,{p:[round(x,3) for x,m in masks[:4]] for p,masks in sam.items()})
 def inside(b):return (xx>=b[0])&(xx<b[2])&(yy>=b[1])&(yy<b[3])
 detected=[(s,b) for l,s,b in boxes if 'mug' in l]
 if not detected or not sam['mug']:return None
 b=max(detected,key=lambda x:x[0])[1]
 m=max(sam['mug'],key=lambda a:a[0]*np.sum(a[1]&inside(b)))[1]
 mug=cloud[m&(d>0)&inside(b)]
 if len(mug)<45:return None
 top=np.percentile(mug[:,2],98)
 rim=mug[mug[:,2]>top-.019,:2]
 if len(rim)<8:return None
 c=np.median(rim,0)
 fit=least_squares(lambda x:norm(rim-x[:2],axis=1)-x[2],np.r_[c,np.median(norm(rim-c,axis=1))],loss='soft_l1',f_scale=.002)
 center=np.r_[fit.x[:2],top]
 radius=fit.x[2]
 note('rim',center,radius,len(rim))
 if not need:return center
 mw=np.zeros_like(d,bool)
 for l,s,b in boxes:
  if 'microwave' in l:mw|=inside(b)
 for key in ['microwave oven','microwave door']:
  for s,m in sam[key][:3]:
   if (m&mw).sum()>.25*m.sum():mw|=m
 return center,radius,mug,cloud[mw&(d>0)],cloud[d>0]
def peak(v,step=.008):
 a,c=np.unique(np.round(v/step),return_counts=True)
 return a[np.argmax(c)]*step
def solve(state,observe,step,models,note,frame):
 cu,sa,di=[models[k] for k in ('curobo','sam','dino')]
 t=0;grip=-1.;held=False;stamp=0
 def filtered(z,K,T):
  # The simulated hand includes a wrist housing and opened fingers beyond the planning spheres.
  yy,xx=np.indices(z.shape)
  ray=np.stack([xx+.5,yy+.5,np.ones_like(z)],axis=-1)@np.linalg.inv(K).T
  hand=(ray*z[:,:,None]@T[:3,:3].T+T[:3,3]-state[1])@state[2]
  x,y,b=hand.transpose(2,0,1)
  wrist=(abs(x)<.085)&(abs(y)<.109)&(b<-.054)&(b>-.245)
  palm=(abs(x)<.040)&(abs(y)<.104)&(b<-.030)&(b>=-.054)
  note('hand mask',int((wrist|palm).sum()))
  return cu('depth',np.where(wrist|palm,0.,z),K,T,state[0])
 def scan(need):
  im,z,K,T=observe()
  d,pts,n=filtered(z,K,T)
  note('map',len(pts),n)
  return estimate(im,d,K,T,sa,di,note,need),pts
 res,pts=scan(True)
 if res is None:return 'no_mug'
 c,r,mug,mw,cloud=res
 table=peak(cloud[(cloud[:,0]>.3)&(cloud[:,0]<.9),2])
 h=c[2]-table
 if not .012<r<.075 or h<.04:return 'bad_rim'
 mw=mw[(mw[:,2]>table+.02)&(norm(mw[:,:2],axis=1)<1.05)]
 if len(mw)<100:return 'no_oven'
 front=peak(mw[:,1])
 wall=mw[abs(mw[:,1]-front)<.032]
 if len(wall)<30:return 'no_opening'
 left,right=np.percentile(wall[:,0],[4,96]);height=np.percentile(wall[:,2],96)
 opening=np.array([left+.44*(right-left),front,height])
 door=mw[(mw[:,1]<front-.036)&(mw[:,0]<left+.04)]
 if len(door)<20:return 'no_door'
 hinge=np.r_[left,front,height]
 # Require door support within a swing radius of the estimated front edge.
 door=door[norm(door[:,:2]-hinge[:2],axis=1)<(right-left)]
 if len(door)<20:return 'no_contiguous_panel'
 tip=np.percentile(door,4,axis=0)
 note('scene',table,c,r,opening,tip,hinge)
 world=np.vstack([pts,cloud[::3]])
 world=world[(world[:,2]>=table-.012)&(world[:,2]<.72)&(norm(world[:,:2],axis=1)<1.)]
 world=world[np.unique(np.round(world/.007),axis=0,return_index=True)[1]]
 target=cKDTree(mug).query(world)[0]<.019
 target|=(norm(world[:,:2]-c[:2],axis=1)<r+.015)&(world[:,2]<c[2]+.018)
 # Complete the visible handle in 3D when zoom blur clips the semantic mask at the image edge.
 seedpoints=mug[(mug[:,2]>table+.018)&(mug[:,2]<c[2]+.01)]
 candidates=(world[:,2]>table+.014)&(world[:,2]<c[2]+.01)&(world[:,1]<c[1]-r*.75)&(abs(world[:,0]-c[0])<r*.75)
 if len(seedpoints)>0:
  for _ in range(4):
   linked=candidates&(cKDTree(seedpoints).query(world)[0]<.014)
   target|=linked
   seedpoints=np.vstack([seedpoints,world[linked]])
 free=world[~target]
 # Conservative completion behind observed elevated surfaces, in camera ray direction.
 back=free[free[:,2]>table+.035]
 rays=back-observe()[3][:3,3]
 rays/=norm(rays,axis=1,keepdims=True)
 padded=np.vstack([back+rays*l for l in (.012,.024,.036,.048,.060)])
 # Do not extrude the lip into the observed opening or invent a back wall.
 aperture=(padded[:,0]>left+.10*(right-left))&(padded[:,0]<right-.17*(right-left))&(padded[:,1]>front-.01)&(padded[:,2]<height-.008)
 padded=padded[(padded[:,2]>table)&~aperture]
 free=np.vstack([free,padded])
 world=np.vstack([world,padded])
 # Suppress stray table/background points in semantic masks; include rim, walls, protrusions.
 body=(norm(mug[:,:2]-c[:2],axis=1)<r+.012)&(mug[:,2]>=table-.004)&(mug[:,2]<c[2]+.008)
 appendage=(abs(mug[:,0]-c[0])<r*.75)&(mug[:,1]<c[1]-r*.75)&(mug[:,1]>c[1]-2.35*r)&(mug[:,2]>table+.014)&(mug[:,2]<c[2])
 payload=(mug[body|appendage]-c)[::3]
 note('payload points',len(payload))
 def refresh():
  nonlocal free,stamp
  im,z,K,T=observe()
  d,pts,n=filtered(z,K,T)
  projected=(free-T[:3,3])@T[:3,:3]
  uv=(projected@K.T)[:,:2]/np.maximum(projected[:,2:],.001)
  x,y=np.floor(uv).astype(int).T
  ok=(x>=0)&(x<d.shape[1])&(y>=0)&(y<d.shape[0])&(projected[:,2]>.06)
  keep=np.ones(len(free),bool)
  keep[ok]=d[y[ok],x[ok]]<projected[ok,2]+.04
  load=state[1]+state[2]@R0.T@(c-grasp)
  add=pts[(norm(pts-load,axis=1)>.16)&(pts[:,2]>table+.012)&(norm(pts[:,:2],axis=1)<1.)]
  note('refresh',n,(~keep).sum(),len(add))
  free=np.vstack([free[keep],add]);stamp=t
 def track_rim(expected):
  # Track the target recognized before lift by its visible raised circular edge.
  im,z,K,T=observe()
  d,_,_=filtered(z,K,T)
  y,x=np.nonzero(d)
  xyz=(np.stack([x+.5,y+.5,np.ones_like(y)],axis=1)@np.linalg.inv(K).T*d[y,x,None])@T[:3,:3].T+T[:3,3]
  diff=xyz-expected
  ring=xyz[(abs(norm(diff[:,:2],axis=1)-r)<.017)&(abs(diff[:,2])<.019)]
  if len(ring)<50:return None
  ztop=np.percentile(ring[:,2],95)
  edge=ring[ring[:,2]>ztop-.009,:2]
  if len(edge)<25:return None
  fit=least_squares(lambda x:norm(edge-x,axis=1)-r,expected[:2],loss='soft_l1',f_scale=.003).x
  v=edge-fit; good=abs(norm(v,axis=1)-r)<.005
  bins=np.unique(np.floor(np.arctan2(v[good,1],v[good,0])*6/np.pi))
  note('depth rim',len(edge),int(good.sum()),len(bins),fit,ztop)
  if good.sum()>=24 and len(bins)>=5 and norm(fit-expected[:2])<.025:return np.r_[fit,ztop]
  return None
 def plot(phase,route,p,ok,obstacles):
  img=Image.new('RGB',(320,320),'#141920');dr=ImageDraw.Draw(img)
  def xy(x):return (int(160+275*x[1]),int(300-275*x[0]))
  dr.point([xy(v) for v in world],fill='#41617d')
  dr.point([xy(v) for v in obstacles],fill='#efad7f')
  if len(route)>1:dr.line([xy(v) for v in route],fill='lime' if ok else 'yellow',width=2)
  x,y=xy(p);dr.ellipse((x-3,y-3,x+3,y+3),outline='white')
  dr.text((4,4),f't={t} {phase} '+('accepted' if ok else 'candidate'))
  dr.text((4,20),f'cached depth 0 / refresh {stamp}   base XY')
  dr.text((4,36),'TCP exclusions: no independent C-space volumes')
  dr.text((4,304),'blue mapped / orange obstacles / white TCP goal')
  frame(np.array(img))
 def act(a,phase):
  nonlocal state,t
  state=step(np.r_[a,grip],phase);t+=1
 def move(p,R,phase,obstacles=None,carry=False,support=False):
  if obstacles is None:obstacles=free
  dest=p-.097*R[:,2]
  q=Rot.from_matrix(R).as_quat()[[3,0,1,2]]
  plot(phase,[],p,False,obstacles)
  route=cu('plan',state[0],obstacles,dest,q)
  if isinstance(route,str):
   note('rejected',phase,p,route);return False
  hand,w=route
  mats=Rot.from_quat(w[:,[1,2,3,0]]).as_matrix()
  tcp=hand+.097*mats[:,:,2]
  if carry:
   checkpoints=obstacles[obstacles[:,2]>table+.015]
   if support:
    resting=(checkpoints[:,0]>left+r)&(checkpoints[:,0]<right-r)&(checkpoints[:,1]>front-.012)&(checkpoints[:,2]<shelf+.012)
    checkpoints=checkpoints[~resting]
   tree=cKDTree(checkpoints)
   local=(payload+c-grasp)@R0
   sweep=(local[None]@mats.transpose(0,2,1)+tcp[:,None]).reshape(-1,3)
   distances,idx=tree.query(sweep)
   j=np.argmin(distances);gap=distances[j]
   note('closest',sweep[j],tree.data[idx[j]],'max tilt',np.arccos(np.clip(-mats[:,2,2].max(),-1,1)))
   note('load clearance',phase,gap)
   if gap<.012:
    plot(phase,tcp,p,False,obstacles);return False
  note('accepted',phase,p,len(tcp))
  plot(phase,tcp,p,True,obstacles)
  idx=0
  for nstep in range(15 if phase=='insert' else (28 if phase=='close' else 78)):
   while idx<len(tcp)-1 and norm(tcp[idx]-state[1])<.013 and norm(Rot.from_matrix(mats[idx]@state[2].T).as_rotvec())<.09:idx+=1
   delta=tcp[idx]-state[1]
   rv=Rot.from_matrix(mats[idx]@state[2].T).as_rotvec()
   if idx==len(tcp)-1 and norm(delta)<(.005 if phase=='insert' else .003) and norm(rv)<.035:break
   if idx==len(tcp)-1 and nstep>26 and norm(delta)<.008:break
   if phase=='close' and idx>=len(tcp)-2 and norm(delta)<.008:break
   if norm(delta)>.05 or norm(rv)>.38:
    note('tracking error',idx,delta,rv);return False
   act(np.r_[delta*.55,rv*.34],phase)
  note('arrival',phase,state[1],state[3],norm(p-state[1]))
  return norm(p-state[1])<.018
 def squeeze(g):
  nonlocal grip
  grip=g
  for i in range(14):act(np.zeros(6),'gripper')
  note('gripper',state[1],state[3])
 R0=yaw(np.pi/2)
 near=cloud[(cloud[:,2]>c[2]+h)&(norm(cloud[:,:2]-c[:2],axis=1)<.25)]
 risk=len(near)>25 and np.median(near[:,0])<c[0]+.028
 offset=0.
 if risk:
  gap=np.percentile(norm(near[:,:2]-(c[:2]-[r,0]),axis=1),3)
  pitch=.33+np.clip((.132-gap)*4,0,.17)
  note('projected wrist gap',gap,pitch)
  R0=Rot.from_rotvec([pitch,0,0]).as_matrix()@R0
 note('pinch offset',offset)
 grasp=c-np.array([np.sqrt(r*r-offset**2),offset,.016])
 high=grasp+Z*max(.075,h)
 via=state[1].copy()
 via[1]=grasp[1];via[2]=max(via[2],high[2])
 if not move(via,R0,'align',world):return 'align_failed'
 if not move(high,R0,'approach',world):return 'unreachable_approach'
 if not move(grasp,R0,'grasp'):return 'unreachable_grasp'
 squeeze(1.)
 if not move(high,R0,'lift',carry=True):return 'lift_failed'
 check,_=scan(False)
 if check is None:check=track_rim(c+state[1]-grasp)
 if check is None or norm(check-c-(state[1]-grasp))>.045:return 'unverified_hold'
 stage=opening.copy()
 stage[1]-=r+.018
 stage[2]=table+h+.009
 # Estimate lateral clearance to the open door rather than assuming its swing.
 border=door[(abs(door[:,1]-stage[1])<.035)&(door[:,2]>height*.55)]
 if len(border)>10:stage[0]=max(stage[0],min(opening[0]+r*.72,np.percentile(border[:,0],85)+r+.111))
 note('staging',stage,risk)
 above=stage+c*0+grasp-c+Z*h
 transit=max(height+h+.045,above[2])
 cross=tip.copy();cross[0]=min(cross[0]+r,left-r*1.35);cross[1]=stage[1];cross[2]=transit
 via[0]=cross[0];via[2]=transit
 for name,point in [('clear',via),('mid',(via+cross)/2),('cross',cross),('over',np.r_[above[:2],transit]),('transfer',above)]:
  if name=='mid':
   refresh()
   if risk:note('preserving inclination',R0)
  if move(point,R0,name,carry=True):continue
  if name=='transfer':
   shift=np.array([r*.45,0.,0.])
   if move(point+shift,R0,name,carry=True):
    stage+=shift;above+=shift;continue
  if name in ('cross','clear','mid'):
   if any(move(point+[u*r,0,v*h],R0,name,carry=True) for u,v in [(-1,0),(0,-.2),(-2,-.15),(-2,.55)]):continue
  return name+'_failed'
 if not move(stage+grasp-c,R0,'setdown',carry=True):
  if not move(stage+grasp-c+Z*.026,R0,'setdown',carry=True):return 'setdown_failed'
 squeeze(-1.)
 if not move(above,R0,'retreat'):return 'retreat_failed'
 # Identify lateral protrusion using fitted rim and the outer mug pixels.
 outer=mug[(norm(mug[:,:2]-c[:2],axis=1)>r+.008)&(mug[:,2]>table+.16*h)&(mug[:,2]<c[2])]
 if len(outer)<10:
  outer=seedpoints[norm(seedpoints[:,:2]-c[:2],axis=1)>r+.008]
  if len(outer)<10:return 'no_handle'
 vec=np.median(outer[:,:2],axis=0)-c[:2]
 reach=np.percentile(norm(outer[:,:2]-c[:2],axis=1),90)
 handle=unit(np.r_[vec,0.])*(reach-.008)
 handle[2]=np.percentile(outer[:,2],75)-c[2]-.012
 obs,_=scan(True)
 if obs is not None:
  cc,rr,mm,_,_=obs
  protrude=mm[norm(mm[:,:2]-cc[:2],axis=1)>r+.008]
  if norm(cc[:2]-stage[:2])<.024 and abs(rr-r)<.009 and len(protrude)>15:
   direct=unit(np.r_[np.median(protrude[:,:2],axis=0)-cc[:2],0.])
   if direct[1]<-.75:
    reread=protrude[(protrude[:,2]>table+.018)&(protrude[:,2]<cc[2])]
    if len(reread)>18:
     observed=np.percentile(norm(reread[:,:2]-cc[:2],axis=1),90)
     if abs(observed-reach)>.006:reach=observed
    handle[:2]=direct[:2]*(reach-.008)
    stage[:2]=cc[:2]
 note('handle',handle,len(outer))
 top=stage.copy();top[2]=table+h
 c=top
 grasp=c+handle
 R0=yaw(np.pi/2)
 pre=grasp+Z*h
 shelf=table
 def carry_handle():
  nonlocal shelf
  if not move(pre,R0,'handle_pre'):
   if not move(pre+Z*.028,R0,'handle_pre'):return 'handle_pre_failed'
  if not move(grasp,R0,'handle'):return 'handle_failed'
  squeeze(1.)
  ledge=wall[(wall[:,0]>left+.1*(right-left))&(wall[:,0]<right-.25*(right-left))&(wall[:,2]<height*.55)]
  shelf=np.percentile(ledge[:,2],65) if len(ledge)>10 else table+h*.45
  lift=grasp+Z*(shelf-table+.012)
  note('ledge',shelf,lift)
  if not move(lift,R0,'handle_lift',carry=True):return 'handle_lift_failed'
  check,_=scan(False)
  if check is None:check=track_rim(c+state[1]-grasp)
  if check is None or check[2]-c[2]<.55*(state[1]-grasp)[2] or norm(check-c-(state[1]-grasp))>.04:return 'handle_unverified'
  inside=lift.copy()
  for frac in (.85,.40,.10,-.15,-.45):
   inside[0]=lift[0]+np.clip((opening[0]-lift[0])*.75,-r*.5,r*.5)
   inside[1]=front-frac*r
   inside[2]=lift[2]-max(0,.55-frac)*.015
   passed=False
   for angle in ([0.,.22,.42] if frac>.3 else [.28,.46,.57,0.]):
    tilt=Rot.from_rotvec([angle,0,0]).as_matrix()@R0
    if move(inside,tilt,'insert',carry=True,support=True):
     passed=True;break
   if not passed:
    if state[1][1]<front-.5*r:return 'insertion_failed'
    break
  squeeze(-1.)
  back=lift.copy();back[1]=front-r*1.4;back[0]=inside[0]
  if not move(back,R0,'withdraw'):
   if not move(pre,R0,'withdraw_high'):return 'withdraw_failed'
  note('released',scan(False)[0])
  return None
 err=carry_handle()
 if err:return err
 squeeze(1.)
 panel=(free[:,0]<left+.055)&(free[:,1]<front+.022)&(free[:,1]>tip[1]-.075)&(free[:,0]>min(tip[0],left)-.12)&(free[:,2]<height+.025)&(free[:,2]>table+.008)
 clear=free[~panel]
 rad=norm((tip-hinge)[:2])*.78
 angle=np.arctan2(tip[1]-front,tip[0]-left)
 high=state[1].copy();high[2]=height+.075
 if not move(high,R0,'clear_frame',clear):return 'frame_blocked'
 for a in np.linspace(angle-.49,.115,13):
  p=hinge+np.array([rad*np.cos(a),rad*np.sin(a),-(height-table)*.12])
  if a==angle-.49:
   preclose=p.copy();preclose[2]=high[2]
   if not move(preclose,Rot.from_rotvec([0,-.36,0]).as_matrix()@R0,'preclose',clear):
    if not move(preclose,R0,'preclose',clear):return 'preclose_failed'
  bias=np.clip((left+.04-p[0])*3.0,0.,.44)
  for b in (bias,0.,.25):
   if move(p,Rot.from_rotvec([0,-b,0]).as_matrix()@R0,'close',clear):break
  else:return 'door_blocked'
 return 'goal_unmet'


