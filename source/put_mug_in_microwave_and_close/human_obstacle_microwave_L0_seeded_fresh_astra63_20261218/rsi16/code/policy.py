import numpy as np,json
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from sense import detect
from PIL import Image
Z=np.array([0.,0.,1.])
Y=np.array([0.,1.,0.])
X=np.array([1.,0.,0.])
class Stop(Exception):pass
def mode(x):
 a,n=np.unique(x.round(3),return_counts=True);return a[n.argmax()]
class Policy:
 def __init__(self,obs,step,w,log,save):
  self.initial_tcp=obs['tcp'];self.home=obs["j"].copy();self.o=obs;self.step=step;self.w=w;self.log=log;self.save=save;self.grip=-1;self.held=None
 def look(self):
  d=self.o['agentview']
  xyz,valid,pts=self.w.cloud(d)
  _,_,wr=self.w.cloud(self.o['robot0_eye_in_hand'])
  boxes,masks=detect(d['rgb'])
  self.boxes=boxes
  v,u=np.indices(valid.shape)
  def pixels(label):
   candidates=[(score,(u>x)&(u<r)&(v>y)&(v<b)) for l,(x,y,r,b),score in boxes if label in l]
   result=masks.get(label)
   if candidates:
    box=max(candidates,key=lambda a:a[0])[1]
    if result is None or (result&box).sum()<.3*result.sum():result=box
   if result is None:raise Stop('unrecognized '+label)
   return xyz[valid&result]
  self.table=mode(xyz[valid,2])
  mug=pixels('mug');hand=pixels('hand');oven=pixels('microwave oven')
  inside=lambda a:(a[:,0]>.12)&(a[:,0]<1.05)&(a[:,2]>self.table+.015)&(a[:,2]<self.table+.45)&(a[:,1]>np.median(hand[:,1])+.11)&(a[:,1]<.58)
  oven=oven[inside(oven)]
  if len(oven)<500 or np.ptp(oven[:,0])<np.ptp(oven[:,2])*.9:
   cloud=xyz[valid];oven=cloud[inside(cloud)]
   roof=mode(oven[oven[:,2]>self.table+.1,2])
   flat=oven[abs(oven[:,2]-roof)<.003]
   lower,upper=np.percentile(flat,[2,99],axis=0)
   oven=oven[(oven[:,0]>lower[0]-.02)&(oven[:,0]<upper[0]+.02)&(oven[:,1]>lower[1]-.033)&(oven[:,2]<roof+.005)]
   self.log('workspace oven fallback',points=len(oven))
  mug=mug[(mug[:,2]>self.table+.01)&(mug[:,2]<np.median(mug[:,2])+.12)]
  top=np.percentile(mug[:,2],99)
  rim=mug[mug[:,2]>top-.005,:2]
  if len(rim)<15:raise Stop('rim unseen')
  cx,cy,r=least_squares(lambda x:np.linalg.norm(rim-x[:2],axis=1)-x[2],[*np.median(rim,axis=0),np.ptp(rim,axis=0).min()/2],loss='soft_l1',f_scale=.002).x
  self.r=r;self.c=np.array([cx,cy,top]);self.height=top-self.table
  self.handtop=np.percentile(hand[:,2],99)
  self.near=np.percentile(hand[:,0],2)-r-.10
  oven=oven[oven[:,2]>self.table+.01]
  lo,hi=np.percentile(oven,[1,99],axis=0)
  self.front=mode(oven[(oven[:,2]<hi[2]-.025)&(oven[:,0]<lo[0]+.6*(hi[0]-lo[0])),1])
  face=oven[(abs(oven[:,1]-self.front)<.005)&(oven[:,2]<hi[2]-.003)]
  if len(face)>40:lo[0]=max(lo[0],np.percentile(face[:,0],2)-.018)
  self.entry=np.array([lo[0]+.388*(hi[0]-lo[0]),self.front, self.table+.19*(hi[2]-self.table)])
  floor=oven[(oven[:,0]<self.entry[0]+self.r)&(oven[:,0]>self.entry[0]-self.r)&(oven[:,1]>self.front+.01)&(oven[:,2]<(self.table+hi[2])*.5)]
  if len(floor)>10:self.entry[2]=np.median(floor[:,2])
  self.hinge=lo[0];self.roof=hi[2]
  from itertools import product
  margin=np.array([u for u in product(range(-2,3),repeat=3) if np.linalg.norm(u)<=2.1])*.007
  dense=np.unique(np.round(hand/.009),axis=0)*.009
  expanded=(dense[:,None,:]+margin[None,:,:]).reshape(-1,3)
  self.expanded=expanded
  self.pts=np.concatenate([pts,wr,hand])
  x,y,z=self.pts.T
  self.pts=self.pts[(x>.10)&(x<1.)&(abs(y)<.65)&(z>self.table-.012)&(z<.65)]
  x,y,z=xyz[valid].T
  panel=(abs(x-self.hinge)<self.r*3)&(y>self.front-self.r*3.6)&(y<self.front-self.r*.9)&(z>self.table+.06)&(z<self.roof-.01)
  xx=x[panel];yy=y[panel]-self.front
  self.slope=0.;self.edge=self.hinge
  if len(xx)>50:
   for k in range(3):
    slope,edge=np.polyfit(yy,xx,1)
    fit=abs(xx-slope*yy-edge)<self.r*.32
    if fit.sum()<40:break
    xx=xx[fit];yy=yy[fit]
    if np.ptp(yy)>self.r*1.6:
     self.slope=slope;self.edge=edge
  self.oblique=self.slope>.18
  self.log('panel',slope=self.slope,edge=self.edge)
  self.log('observed',cup=self.c,radius=r,table=self.table,handtop=self.handtop,oven=[lo,hi],entry=self.entry,mapped=len(self.pts),hand_pixels=len(hand),boxes=boxes)
  self.save('initial',self.o)
 def move(self,name,tcp,R,contact=None):
  self.phase=name
  scene=self.pts
  if contact is not None:scene=scene[~contact(scene)]
  pos=tcp-R[:,2]*.0965
  quat=np.roll(Rot.from_matrix(R).as_quat(),1)
  route=self.w.req('plan',(self.o['j'],scene,pos,quat,self.held,bool(self.grip==1 and self.held is None and self.o['gap']<.01)))
  self.log('plan',scene=scene,name=name,target=tcp,rotation=R,excluded=len(self.pts)-len(scene),route=route)
  if route is None:raise Stop('no path '+name)
  fast=name in ('above','raise','cross','lower','clear','predoor')
  i=0
  for tick in range(130):
   q=self.o['j']
   if tick>(30 if name=='insert' and self.oblique else 17) and name in ('insert','door','push') and np.linalg.norm(self.o['tcp']-tcp)<.032:break
   if tick>32 and name in ('insert','push','place'):break
   if tick>60 and name=='door':break
   while i<len(route)-1 and np.max(abs(route[i]-q))<(.095 if fast else .068):i+=1
   if i==len(route)-1 and np.max(abs(route[-1]-q))<.002:break
   self.o=self.step(np.r_[np.clip((route[i]-q)/.085,-1 if fast else -.59,1 if fast else .59),self.grip],name)
  self.log('arrive',name=name,tcp=self.o['tcp'],err=self.o['tcp']-tcp,gap=self.o['gap'])
  self.save(name,self.o)
  if name=='place' and np.linalg.norm(self.o['tcp']-tcp)>.012:
   for delta in [.018,.011]:
    try:self.move('edge_lift',tcp+Z*delta,R,contact)
    except Stop as ex:
     if str(ex).startswith('no path'):continue
     raise
    break
  elif np.linalg.norm(self.o['tcp']-tcp)>.035:raise Stop('tracking '+name)
 def hold(self,g,n):
  self.grip=g
  for _ in range(n):self.o=self.step(np.r_[np.zeros(7),g],self.phase)
 def run(self):
  self.look()
  R=np.stack([-Y,-X,-Z],axis=1)
  p=self.c-X*(self.r-.003)-Z*.018
  def cup(a):return (np.linalg.norm(a[:,:2]-self.c[:2],axis=1)<self.r*1.9)&(a[:,2]>self.table+.009)&(a[:,2]<self.c[2]+.015)
  self.move('above',p+Z*.10,R)
  self.move('grasp',p,R,cup)
  self.hold(1,16)
  self.pts=self.pts[~cup(self.pts)]
  h=self.height;r=self.r
  self.held=np.array([[0,-r+.003,.0965-.018+dz,r] for dz in (r,h-r)])
  self.move('lift',p+Z*.093,R,lambda a:(a[:,2]<self.table+.01)&(np.linalg.norm(a[:,:2]-p[:2],axis=1)<r*2))
  xyz,valid,_=self.w.cloud(self.o['agentview'])
  predicted=self.o['tcp']+X*(r-.003)+Z*.018
  pts=xyz[valid]
  near=pts[(abs(np.linalg.norm(pts[:,:2]-predicted[:2],axis=1)-r)<.012)&(pts[:,2]<predicted[2]-.018)&(pts[:,2]>predicted[2]-h+.008)]
  self.log('holding',points=len(near),prediction=predicted)
  if len(near)<30:raise Stop('lift unconfirmed')
  gate=self.entry-Y*(r-.003)+Z*(h-.018)
  high=self.handtop+h+.055
  for label,x,y,z in [('raise',self.near,p[1],high),('cross',self.near,.12,high),('lower',gate[0],gate[1]-r*1.8,gate[2]+.025)]:
   if label=='lower':
    R=np.stack([X,-Y,-Z],axis=1)
    for dx,dy in [(0,0),(0,.016),(.019,.01),(-.013,.018)]:
     try:self.move(label,np.array([x+dx,y+dy,z]),R)
     except Stop as ex:
      if str(ex).startswith('no path'):continue
      raise
     break
    else:raise Stop('no descent')
    continue
   self.move(label,np.array([x,y,z]),R)
  floor_allowed=lambda a:(abs(a[:,0]-gate[0])<r*1.65)&(a[:,1]>self.front-.016)&(a[:,2]<self.entry[2]+.014)
  for tilt,offset in [(.42,.30),(.45,.34),(.48,.41),(.38,.40)]:
   RP=Rot.from_rotvec(tilt*X).as_matrix()@R
   dest=gate-Y*(r*offset)+Z*(.011+r*tilt*.55)
   try:self.move('place',dest,RP,floor_allowed)
   except Stop as ex:
    if str(ex).startswith('no path'):continue
    raise
   break
  else:raise Stop('placement unreachable')
  for ang,advance in [(.72,.70),(.66,.45),(.57,.20),(.53,.0)]:
   pose=Rot.from_rotvec(ang*X).as_matrix()@R
   attempt=gate+Y*r*advance+Z*.014
   try:self.move('insert',attempt,pose,floor_allowed)
   except Stop as ex:
    if str(ex).startswith('no path'):continue
    raise
   RP=pose;dest=attempt;break
  self.hold(-1,10);self.held=None
  self.move('release',dest-RP[:,2]*.09,RP)
  self.pts=np.concatenate([self.pts,self.expanded])
  self.hold(1,12)
  push=gate-Z*.028+Y*r
  Rpush=Rot.from_rotvec(.63*X).as_matrix()@R
  try:self.move('behind',push-Y*(r*1.75),Rpush)
  except Stop as ex:
   if not str(ex).startswith('no path'):raise
   self.move('clear',push-Y*.09+Z*(self.roof+.038),R)
   self.close_door(R);return
  for ang,advance in [(.82,-.023),(.73,-.031),(.70,-.038)]:
   try:self.move('push',push+Y*advance,Rot.from_rotvec(ang*X).as_matrix()@R,floor_allowed)
   except Stop as ex:
    if str(ex).startswith('no path'):continue
    raise
   break
  else:self.log('defer_push_to_door')
  self.move('withdraw',push-Y*.09,Rpush)
  self.move('clear',push-Y*.09+Z*(self.roof+.038),R)
  self.close_door(R)
 def close_door(self,R):
  x,y,z=self.pts.T
  panel=self.pts[(abs(x-self.hinge)<self.r*1.25)&(y>self.front-self.r*3.5)&(y<self.front-self.r*.6)&(z>self.table+.045)&(z<self.roof)]
  adjust=self.oblique or (self.hinge>self.edge+.009 and self.slope>=-.03)
  if len(panel)>60 and adjust:
   self.hinge=np.percentile(panel[:,0],73)
  if self.oblique:self.hinge=self.edge
  hinge=np.array([self.hinge,self.front,self.roof*.88])
  length=(self.roof-self.table)*.81
  if not adjust:length=(self.entry[0]-self.hinge)*1.23
  if self.oblique:length=(self.roof-self.table)*.62
  def door(a):
   if self.oblique:return (np.abs(a[:,0]-self.hinge-self.slope*(a[:,1]-self.front))<.054)&(a[:,1]<self.front)&(a[:,2]<self.roof+.01)
   return (np.abs(a[:,0]-self.hinge)<.048)&(a[:,1]<self.front)&(a[:,2]<self.roof+.01)
  def alternatives(stage,targets):
   for pt,rot in targets:
    try:self.move(stage,pt,rot,door);return
    except Stop as ex:
     if not str(ex).startswith('no path'):raise
   raise Stop('no path '+stage)
  targets=[(hinge-X*dx-Y*(length-dy)+Z*dz,Rot.from_rotvec(t*Y).as_matrix()@R) for dx,dy,dz,t in [(.08,0,.11,0),(.07,.018,.065,0),(.10,.045,.092,0),(.079,0,.053,-.32),(.095,.04,.035,.28),(.10,.065,.14,0)]]
  if self.o['j'][0]<-.35 or abs(self.o['j'][2])>.9:
   yaw=np.arctan2(self.front-length,self.hinge-.08)
   home=self.home.copy();home[0]+=yaw;home[6]+=yaw
   if adjust:home[1]+=.44;home[3]+=.72;home[5]-=.22
   route=self.w.req('plan',(self.o['j'],self.pts,home,np.array([1.,0,0,0]),None,True))
   self.log('neutral route',route=route,joint_target=home,name='reset posture')
   if route is not None:
    i=0
    for tick in range(100):
     q=self.o['j']
     while i<len(route)-1 and abs(route[i]-q).max()<.115:i+=1
     if abs(route[-1]-q).max()<.015:break
     self.o=self.step(np.r_[np.clip((route[i]-q)/.085,-1,1),1],'neutral')
  if adjust:targets.insert(0,(hinge-X*.073-Y*(length-.014)+Z*.085,R))
  start=-2.
  if self.oblique:
   start=-np.pi/2-np.arctan(self.slope)-.42
   pt=hinge+length*np.array([np.cos(start),np.sin(start),0])
   targets=[(pt+Z*dz-X*.012,R) for dz in [.095,.07,.125]]+targets
  alternatives('predoor',targets)
  for angle in np.linspace(start,-.10,6 if self.oblique else 5):
   radial=np.array([np.cos(angle),np.sin(angle),0])
   targets=[(hinge+(length+dl)*radial+Z*dz,Rot.from_rotvec(t*X).as_matrix()@R) for dl,dz,t in [(0,0,0),(-.022,0,0),(-.045,-.007,.10),(-.031,.009,.24),(-.052,0,.39),(-.065,-.012,.28),(-.019,-.024,-.13)]]
   if self.oblique:
    targets=[(hinge+(length+dl)*radial+Z*dz,Rot.from_rotvec(t*Y).as_matrix()@R) for dl,dz,t in [(0,.009,0),(-.012,0,-.15),(.009,.014,.13),(-.032,.009,-.25)]]+targets
   if angle<-1.4:
    for dx in [.058,.042,.031]:
     for tilt in [-.25,.22,0.]:
      targets.append((hinge+X*(dx if angle>-1.6 else -dx)-Y*length*.69+Z*.013,Rot.from_rotvec(tilt*Y).as_matrix()@R))
   alternatives('door',targets)
  self.hold(1,6)
