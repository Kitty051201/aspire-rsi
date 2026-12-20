import numpy as np,cv2
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree
from client import call
class Stop(Exception):pass
def project(d,K,X):
 y,x=np.indices(d.shape)
 return ((np.stack([x+.5,y+.5,np.ones_like(y)],-1)@np.linalg.inv(K).T)*d[...,None])@X[:3,:3].T+X[:3,3]
def bounds(p):
 return np.percentile(p,[1,99],axis=0)
class Policy:
 def __init__(self,see,step,state,log,scale,video):
  self.see=see;self.step=step;self.state=state;self.log=log;self.scale=scale;self.video=video;self.g=-1;self.hold=False
 def scan(self):
  views=self.see();rgb,_,K,X=views[0];a,self.cloud=call(12618,views,self.state()[0])
  d=a[0][0];w=project(d,K,X);valid=(d>0)&(w[:,:,0]>.15)&(w[:,:,0]<1)
  self.log('filter',[(n,k) for _,n,k in a],len(self.cloud))
  z=w[valid,2];self.table=np.round(z,3);u,n=np.unique(self.table,return_counts=True);self.table=u[n.argmax()]
  det=call(12612,rgb);self.log('detections',[r for r in det if r[0]])
  def obj(name):
   masks=call(12614,rgb,name)
   def score(item):
    s,b,m=item
    match=max([sc for label,sc,box in det if name in label and np.linalg.norm(np.subtract(box,b))<50]+[0])
    return (s+match+.1)*np.sqrt(np.sum(m&valid))
   if not masks:raise Stop('unseen '+name)
   s,b,m=max(masks,key=score);p=w[m&valid&(w[:,:,2]>self.table+.004)]
   if len(p)<30:raise Stop('sparse '+name)
   self.log(name,s,b,len(p),bounds(p));return p
  self.cup=C=obj('mug');self.bottle=B=obj('soap bottle');self.base=F=obj('white box');M=obj('microwave')
  B=B[B[:,2]>np.percentile(F[:,2],98)+.006]
  if len(B)>30:self.bottle=B
  else:B=self.bottle
  self.top=np.percentile(C[:,2],99);rim=C[C[:,2]>self.top-.007];lo,hi=bounds(rim)
  self.center=(lo+hi)/2;self.radius=(hi[0]-lo[0])/2
  self.height=self.top-self.table
  self.z=np.percentile(M[:,2],98); roof=M[M[:,2]>self.z-.009]
  self.left,self.right=bounds(roof)
  self.front=np.percentile(roof[roof[:,0]>self.left[0]+.07,1],3)
  edge=roof[roof[:,1]>self.front+.006]
  opening=np.percentile(edge[:,0],3) if len(edge)>20 else self.left[0]
  self.left[0]=opening-.019
  self.mid=(self.left[0]+self.right[0])/2
  self.log('geometry',self.table,self.center,self.radius,self.left,self.right,self.front)
  self.map=self.cloud[(self.cloud[:,0]>.14)&(self.cloud[:,2]>self.table+.008)&(self.cloud[:,2]<.65)]
  self.map=self.map[cKDTree(C).query(self.map)[0]>.019]
  self.map=self.map[(np.linalg.norm(self.map[:,:2]-self.center[:2],axis=1)>self.radius+.012)|(self.map[:,2]>self.top+.015)]
  for obstacle in [B,F]:
   lo,hi=bounds(obstacle);lo[0]-=.035;lo[:2]-=.012;hi[:2]+=.012
   grid=np.mgrid[tuple(slice(a,b,.009) for a,b in zip(lo,hi))].reshape(3,-1).T
   self.map=np.vstack([self.map,grid])
  self.kd=cKDTree(self.map)
 def act(self,p,rot,stage):
  _,x,Q,_=self.state()
  delta=np.r_[p-x,(rot*R.from_quat(Q).inv()).as_rotvec()]
  if stage in ['insert','feed','seat','advance','release','unhook','withdraw','door','swing','close','latch']:
   delta[:3]*=min(1,.018/max(1e-6,np.linalg.norm(delta[:3])))
   delta[3:]*=min(1,.10/max(1e-6,np.linalg.norm(delta[3:])))
  action=np.r_[np.clip(delta/self.scale,-1,1),self.g]
  return self.step(action,stage)
 def move(self,name,p,rot=None,contact=False):
  p=np.array(p);rot=rot or self.rot
  q,x,Q,g=self.state()
  cloud=self.map
  if contact:cloud=cloud[(cloud[:,1]<self.front-.055)&(cloud[:,0]>self.left[0]+.045)]
  path,diagnosis=call(12618,q,x,Q,p,rot.as_quat(),cloud)
  self.log('candidate',name,p,diagnosis)
  if path is None and name in ['swing','close','door','pregrasp']:
   for delta in [[.012,-.025,.02],[-.02,-.012,.04],[0,0,-.031]]:
    test=p+delta
    path,diagnosis=call(12618,q,x,Q,test,rot.as_quat(),cloud)
    if path is not None:
     p=test;self.log('alternative',name,p);break
  if path is None:raise Stop('no_plan '+name)
  if name in ('rim','lift','lower') or contact and name in ['insert','feed','seat','advance','unhook','withdraw','door','latch','push','swing','close']:
   A=R.from_quat(Q)
   rv=(rot*A.inv()).as_rotvec()
   count=int(np.ceil(max(np.linalg.norm(p-x)/.009,np.linalg.norm(rv)/.075)))+1
   path=np.array([np.r_[x+(p-x)*f,(R.from_rotvec(rv*f)*A).as_quat()] for f in np.linspace(0,1,count)])
  if self.hold:
   sample=self.cup[::4]-self.grasp
   for point in path:
    cc=R.from_quat(point[3:])*self.rot.inv()
    pts=cc.apply(sample)+point[:3]
    dist,idx=self.kd.query(pts)
    if dist.min()<.008 and not contact:
     self.log('blocked',point[:3],self.map[idx[dist.argmin()]])
     raise Stop('payload clearance '+name)
  self.log('accepted',name,len(path))
  if self.video:self.record(name,path,cloud,p)
  last=x;lastrot=R.from_quat(Q)
  for point in path[1:]:
   rt=R.from_quat(point[3:]);rv=(rt*lastrot.inv()).as_rotvec()
   dist=np.linalg.norm(point[:3]-last)
   if dist<.006 and np.linalg.norm(rv)<.06:continue
   n=int(np.ceil(max(dist/.019,np.linalg.norm(rv)/.15)))
   for f in np.linspace(1/n,1,n):self.act(last+f*(point[:3]-last),R.from_rotvec(f*rv)*lastrot,name)
   last=point[:3];lastrot=rt
  for i in range(3 if name in ('insert','feed','seat','advance','unhook') else 12):
   _,x,Q,g=self.act(p,rot,name)
   if i>=3 and np.linalg.norm(p-x)<.0025:break
  self.log('arrived',name,x,g)
  if not contact and np.linalg.norm(x-p)>.025:raise Stop('tracking '+name)
 def record(self,name,path,cloud,p):
  import imageio_ffmpeg
  if not hasattr(self,'stream'):
   self.stream=imageio_ffmpeg.write_frames(str(self.video/'planning.mp4'),(800,600),fps=5,codec='libx264',output_params=['-movflags','+faststart']);self.stream.send(None)
  def px(x):return np.int32(np.array([400,30])+x[..., [1,0]]*545)
  for status,color in [('candidate',(250,190,60)),('accepted',(65,220,170))]:
   img=np.zeros((600,800,3),np.uint8)
   for x in px(cloud):cv2.circle(img,x,1,(110,143,182),-1)
   cv2.polylines(img,[px(path)],False,color,2);cv2.circle(img,px(p),7,color,2)
   cv2.putText(img,'cached step 0 | '+name+' '+status,(15,24),0,.55,color,1)
   for i in range(4):self.stream.send(img)
 def grip(self,v,p):
  self.g=v
  for _ in range(13):self.act(p,self.rot,'gripper')
 def run(self):
  try:self.execute()
  finally:
   if hasattr(self,'stream'):self.stream.close()
 def execute(self):
  self.scan()
  angle=-.65
  self.rot=R.from_euler('z',angle)*R.from_quat([1,0,0,0])
  radial=self.rot.apply([0,1,0])
  self.grasp=self.center+radial*(self.radius-.005)
  self.grasp[2]=self.top-.021
  vertical=self.rot
  v=bounds(self.bottle)[0][1]-self.grasp[1]
  lean=np.clip((.19-v)*4.9,0,.34)
  self.log('wrist lean',lean)
  self.rot=R.from_euler('x',lean)*vertical
  self.move('flank',[bounds(self.bottle)[0][0]-.21,self.grasp[1],self.state()[1][2]])
  self.move('pregrasp',self.grasp+[0,-lean*.105,.13]);self.move('rim',self.grasp)
  self.grip(1,self.grasp)
  self.hold=True
  self.move('lift',self.grasp+[0,-lean*.115,.094])
  a=self.see();d,_=call(12618,a,self.state()[0]);w=project(d[0][0],*a[0][2:])
  expected=self.center+[0,0,.094]
  if np.sum(np.linalg.norm(w-expected,axis=-1)<self.radius+.012)<60:raise Stop('lift_unconfirmed')
  margin=self.radius+.20
  x=min(bounds(self.base)[0][0],bounds(self.bottle)[0][0])-margin
  z=self.z+self.height+.055
  y=self.front-self.radius-.045
  for label,pos in [('bypass',[x,self.grasp[1],z]),('cross',[x,y,z]),('align',[self.mid,y,z])]:
   self.move(label,pos)
  upright=R.from_quat([1,0,0,0])
  self.rot=R.from_euler('z',-1.27)*upright
  tilted=R.from_euler('x',.52)*self.rot
  self.move('lower',[self.mid-.03,y,self.grasp[2]+.074],self.rot,True)
  pos=np.array([self.mid-.052,self.front-.018,self.grasp[2]+.079])
  self.move('insert',pos,tilted,True)
  tilted=R.from_euler('x',.68)*self.rot
  pos+=np.array([0,.034,-.017])
  self.move('feed',pos,tilted,True)
  tilted=R.from_euler('x',.69)*R.from_euler('z',-1.41)*upright
  pos+=np.array([.008,.036,-.025])
  self.move('seat',pos,tilted,True)
  tilted=R.from_euler('x',1.045)*R.from_euler('z',-1.53)*upright
  self.move('advance',pos+[.023,.046,-.007],tilted,True)
  self.rot=tilted
  self.see()
  self.g=-1
  release=self.state()[1].copy()
  self.rot=R.from_quat(self.state()[2])
  for _ in range(6):self.act(release,self.rot,'release')
  self.hold=False
  self.g=-1
  self.move('unhook',release+[.004,-.061,.019],R.from_euler('x',.93)*R.from_euler('z',-1.54)*upright,True)
  self.g=-1
  self.move('withdraw',release+[0,-.15,.121],R.from_euler('z',angle)*upright,True)
  views=self.see()
  depths,_=call(12618,views,self.state()[0])
  w=project(depths[0][0],*views[0][2:])
  masks=call(12614,views[0][0],'mug')
  if not masks:return self.door(upright,y)
  points=w[masks[0][2]&(depths[0][0]>0)]
  if len(points)<30 or np.median(points[:,1])<self.front-3*self.radius or np.median(points[:,0])<self.left[0]:return self.door(upright,y)
  lo,hi=bounds(points);self.log('released cup',lo,hi)
  if lo[1]>self.front-.05:return self.door(upright,y)
  u=np.clip((lo[0]+hi[0])/2,self.left[0]+.103,self.mid)
  self.rot=R.from_euler('z',-1.49)*upright
  self.move('orient',[u,y,self.z+.065],contact=True)
  self.grip(1,self.state()[1])
  self.move('push_ready',[u,max(lo[1]-.028,y),self.top*.95],contact=True)
  self.move('push',[u,self.front+.034,self.top*.91],R.from_rotvec([.56,-.22,0])*self.rot,True)
  self.see()
  self.move('clear',[u,y,self.z+.08],contact=True)
  self.door(upright,y)
 def door(self,upright,y):
  self.rot=R.from_euler('z',-.88)*upright
  self.move('door_above',[self.left[0]-.10,y,self.z+.095],contact=True)
  if self.g<0:self.grip(1,self.state()[1])
  height=self.z-.018
  self.move('door',[self.left[0]-.096,self.front-.136,height],contact=True)
  self.move('swing',[self.left[0]+.109,self.front-.115,height],contact=True)
  self.move('close',[self.mid+.034,self.front-.053,height],contact=True)
  self.move('latch',[self.mid+.042,self.front+.003,height-.024],R.from_euler('x',.33)*self.rot,True)
