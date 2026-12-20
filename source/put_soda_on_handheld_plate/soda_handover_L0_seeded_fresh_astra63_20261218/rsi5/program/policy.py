from vision import *
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
class Fail(Exception):pass
def R(w):return Rotation.from_quat(np.roll(w,-1,axis=-1))
def W(r):return np.roll(r.as_quat(),1)
def down(tilt):return Rotation.from_euler('y',-tilt)*Rotation.from_euler('x',np.pi)
def unit(z):return np.array([0.,0.,z])
def norm(x):return np.linalg.norm(x,axis=-1)
def overlap(a,b):
 a,b=np.array(a),np.array(b)
 area=lambda x:np.prod(np.maximum(x[2:]-x[:2],0))
 s=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
 return s/max(1,area(a)+area(b)-s)
class Policy:
 def __init__(self,obs,act,log,engine):
  self.o=obs;self.act=act;self.log=log;self.e=engine;self.g=-1
 def perceive(self):
  obs=self.o['front'];frame=self.e.ask(**obs,q=self.o['q'])
  rgb=obs['rgb'];xyz=frame['xyz'];vox=frame['vox']
  ds=call(12612,'',dict(image=image(rgb)))
  self.log('DINO',detections=ds)
  def detect(name):
   matches=[(b,s) for label,s,b in ds if name.split()[-1] in label]
   candidates=sam(rgb,name)
   if not candidates:raise Fail('no mask '+name)
   score,mask,box=max(candidates,key=lambda row:row[0]+max([s*overlap(b,row[2]) for b,s in matches]+[0]))
   p=xyz[mask];p=p[np.isfinite(p).all(1)]
   self.log(name,box=box,score=score,count=len(p))
   if len(p)<35:raise Fail('too little depth '+name)
   if name=='soda can':
    self.color=np.median(rgb[mask],axis=0)
   return p
  can=detect('soda can');hand=detect('hand')
  vox=vox[(norm(vox[:,:2])>.13)&(norm(vox)<1.08)]
  z,n=np.unique(np.round(vox[:,2],3),return_counts=True);table=z[n.argmax()]
  can=can[can[:,2]>table+.009]
  if len(can)<30:raise Fail('can not separated')
  top=np.percentile(can[:,2],98)
  self.h=top-table
  side=can[can[:,2]<top-.012,:2]
  if len(side)<20:raise Fail('no side')
  center=np.median(can[can[:,2]>top-.007,:2],0)
  x,y,self.radius=least_squares(lambda x:norm(side-x[:2])-x[2],[*center,np.std(side[:,1])*1.5],loss='soft_l1',f_scale=.002).x
  if not .004<self.radius<.045:raise Fail('outside gripper range')
  self.height=.60*self.h
  self.pick=np.array([x,y,table+self.height])
  palm=hand[norm(hand-np.median(hand,0))<np.percentile(norm(hand-np.median(hand,0)),72)]
  self.drop=np.r_[np.median(palm[:,:2],0),np.percentile(palm[:,2],90)]
  self.scene=vox[vox[:,2]>=table-.02]
  self.exclude=(norm(self.scene[:,:2]-self.pick[:2])<self.radius+.012)&(self.scene[:,2]>table+.009)&(self.scene[:,2]<top+.015)
  self.free=self.scene[~self.exclude]
  self.tree=cKDTree(self.free)
  self.log('geometry',pick=self.pick,drop=self.drop,height=self.h,radius=self.radius,table=table,mapped=len(self.scene),excluded=int(self.exclude.sum()))
  self.log('map',cloud=self.scene,excluded=self.scene[self.exclude],cached=self.o['t'])
 def step(self,goal):
  action=np.r_[np.clip((goal-self.o['q'])/.05,-1,1),self.g]
  self.o=self.act(action)
 def hold(self,g,n):
  self.g=g;q=self.o['q']
  for _ in range(n):self.step(q)
 def move(self,phase,options,attached=False):
  for tcp,tilt in options:
   r=down(tilt);off=unit(.0965)
   goal=tcp-r.apply(off)
   scene=self.scene if phase=='pre' else self.free
   result=self.e.ask(q=self.o['q'],points=scene,target=goal,rot=W(r),local=phase=='grasp' and not np.allclose(tcp,self.pick))
   if 'rejected' in result:
    self.log('rejected',phase=phase,target=tcp,detail=str(result['rejected']));continue
   rot=R(result['rotations']);route=result['positions']+rot.apply(off)
   self.log('candidate',phase=phase,target=tcp,route=route)
   if norm(route[-1]-tcp)>.004:
    self.log('endpoint mismatch',error=norm(route[-1]-tcp))
    continue
   excursion=norm(route[:,:2]-tcp[:2]).max()
   length=norm(np.diff(route,axis=0)).sum()
   if (phase=='grasp' and (excursion>.025 or length>norm(tcp-self.o['tcp'])*1.45)) or length>norm(tcp-self.o['tcp'])*2.3+.07:
    self.log('detour',length=length,excursion=excursion)
    continue
   if attached:
    samples=np.linspace(-self.height+self.radius,self.h-self.height-self.radius,6)
    clearance=min(self.tree.query(route+rot.apply(unit(-d)))[0].min()-self.radius for d in samples)
    self.log('payload',minimum=clearance)
    if clearance<-.009:continue
   self.log('accepted',phase=phase,target=tcp,route=route)
   path=result['path'];s=np.r_[0,np.cumsum(np.max(abs(np.diff(path,axis=0)),axis=1))]
   for t in np.arange(.012,s[-1],.012):
    self.step(np.array([np.interp(t,s,p) for p in path.T]))
   for j in range(36):
    if np.max(abs(path[-1]-self.o['q']))<.003 and j>4:break
    self.step(path[-1])
   self.log('arrive',phase=phase,tcp=self.o['tcp'],error=norm(self.o['tcp']-tcp),gap=self.o['gap'])
   if norm(self.o['tcp']-tcp)>(.045 if phase=='grasp' else .027):
    raise Fail('tracking '+phase)
   return
  raise Fail('no feasible '+phase)
 def run(self):
  self.perceive()
  self.move('pre',[(self.pick+unit(self.h*.4+extra),0) for extra in (.055,.085,.063,.049)])
  self.move('grasp',[(self.pick+unit(d),0) for d in (0,.004,.009,.014,.018,.022)])
  self.hold(1,16)
  self.log('close',gap=self.o['gap'])
  high=self.drop[2]+self.height+.055
  self.move('lift',[(np.r_[self.pick[:2],high],a) for a in (0,.20,.06,.14)],True)
  # Verify lifted object from fresh calibrated RGB-D near the gripper
  data=self.o['front'];cloud=self.e.ask(**data,q=self.o['q'],near=True)['xyz']
  masks=sam(data['rgb'],'soda can')
  score,mask,_=masks[0] if masks else (0,np.zeros(cloud.shape[:2],bool),None)
  # Match chromaticity to the original visible surface under a changed shading angle.
  def chroma(a):return a/(a.sum(axis=-1,keepdims=True)+1.)
  color=norm(chroma(data['rgb'])-chroma(self.color))<.115
  local=norm(cloud-self.o['tcp'])<self.h
  mask=(mask & (score>.28) | color) & local & (cloud[:,:,2]<self.o['tcp'][2]+.008)
  points=cloud[mask];hits=int(np.sum(norm(points-self.o['tcp'])<self.h))
  self.log('hold_check',hits=hits,confidence=score)
  if hits<16:raise Fail('lift not confirmed')
  targets=[]
  for tilt in (.32,.50,.65,.15,.40,.54):
   center=self.drop+unit(.026+self.radius*np.sin(tilt))
   targets.append((center+down(tilt).apply(unit(-self.height)),tilt))
  self.move('handover',targets,True)
  self.hold(-1,28)
  raise Fail('not received')
