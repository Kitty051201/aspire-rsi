import numpy as np,cv2,json
from geom import unproject,fk
from rpc import call
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
def detect(x,log):
 rgb=x['rgb']
 m=call('plan',**{k:v for k,v in x.items() if k!='rgb'})
 p=unproject(x,m['z'])
 z=p[:,:,2]
 table=np.bincount(np.clip(np.rint((z[m['z']>0]+1)*1000).astype(int),0,3000)).argmax()/1000-1
 sam=call('sam',rgb=rgb)
 det=call('dino',rgb=rgb)['det']
 v,u=np.indices(z.shape)
 fg=(z>table+.008)&(z<table+.45)&(m['z']>0)
 scene=m['pts'];scene=scene[(scene[:,0]>.05)&(scene[:,0]<1)&(abs(scene[:,1])<.7)&(scene[:,2]>table-.012)&(scene[:,2]<.65)]
 good=fg.copy()
 good[fg]=cKDTree(scene).query(p[fg])[0]<.018
 a=good&(p[:,:,0]>.2)&(p[:,:,0]<.97)&(abs(p[:,:,1])<.48)
 pix=np.rint(p[a][:,:2]*250).astype(int)+[0,130];m2=np.zeros((256,270),'uint8');m2[tuple(pix.T)]=1
 n,l,s,c=cv2.connectedComponentsWithStats(cv2.dilate(m2,np.ones((3,3),'uint8')))
 objs=[]
 for i in range(1,n):
  if s[i,4]<80:continue
  group=l[tuple(pix.T)]==i
  pts=p[a][group]
  if len(pts)<100:continue
  lo,hi=np.percentile(pts,[1,99],axis=0)
  h=hi[2]-table
  if not .09<h<.23 or lo[2]>table+.04:continue
  cap=pts[pts[:,2]>=hi[2]-.003]
  center=np.median(cap[:,:2],axis=0)
  b=pts[pts[:,2]<table+h*.34]
  if len(b)<50:continue
  r=np.ptp(np.percentile(b[:,1],[2,98]))*.5
  if not .013<r<.045 or hi[1]-lo[1]<r*2.65:continue
  uv=np.c_[u[a][group],v[a][group]].mean(0)
  score=np.max(det[:,4]*np.exp(-np.linalg.norm(det[:,:2]*384-uv,axis=1)/20))
  objs.append((float(score),center,r,h))
 stove=[]
 for mask,score in zip(sam['stove'],sam['stovescore']):
  pts=p[good&mask]
  if len(pts)<300:continue
  low,high=np.percentile(pts,[2,98],axis=0)
  if high[2]-low[2]>.065 or low[2]>table+.05:continue
  stove.append((len(pts)*score,(high+low)[:2]/2,high-low,high[2]))
 stove=[k for k in stove if min(k[2][:2])>.10 and max(k[2][:2])<1.3*min(k[2][:2])]
 if not stove or max(k[2][0] for k in stove)<.14:
  low=p[good&(z>table+.014)&(z<table+.05)&(p[:,:,0]>.25)&(abs(p[:,:,1])<.45)]
  if len(low)>500:
   heights=np.round(low[:,2]*1000).astype(int)
   mode=np.unique(heights,return_counts=True)
   level=mode[0][mode[1].argmax()]/1000
   square=low[abs(low[:,2]-level)<.00065]
   square=square[np.max(abs(square[:,:2]-np.median(square[:,:2],0)),axis=1)<.125]
   lo,hi=np.percentile(square,[1,99],axis=0)
   if np.ptp((hi-lo)[:2])<.04:stove=[(len(square),(hi+lo)[:2]/2,hi-lo,np.percentile(low[:,2],92))]
 log('detected',table=table,objs=objs,stove=stove,scene=len(scene),robot=m['robot'].sum(),filtered=(~m['valid'].astype(bool)).sum())
 if len(objs)<2 or not stove:return
 objs=sorted(objs,key=lambda o:-o[0])[:2]
 _,ctr,extent,top=max(stove,key=lambda s:s[0])
 return scene,table,sorted(objs,key=lambda o:o[1][0]),ctr,extent,top

def policy(obs,step,log,record):
 data=detect(obs(),log)
 if data is None:return 'perception'
 scene,table,objs,ctr,extent,top=data
 grip=-1
 placed=[]
 for j,(_,xy,r,h) in enumerate(objs):
  dest=ctr+np.array([(1 if not j else -1)*extent[0]*.237,0])
  if j==0:initial=dict(obs());initial['depth']=call('plan',**{k:v for k,v in initial.items() if k!='rgb'})['z']
  pp=unproject(initial,initial['depth'])
  local=pp- np.r_[xy,table]
  d=local[(np.linalg.norm(local[:,:,:2],axis=2)<3*r)&(local[:,:,1]<-r*1.45)&(local[:,:,2]>.67*h)&(local[:,:,2]<.96*h)]
  if len(d)<15:return 'handle missing'
  offset=np.r_[np.median(d[:,0])-.003,np.percentile(d[:,1],40)]
  log('handle',offset=offset,count=len(d))
  grasp=table+np.percentile(d[:,2],55)-.005
  landing=top+grasp-table+.008
  high=max(scene[(scene[:,0]>.25)&(scene[:,2]<.4),2].max()+h*.8,landing+.09)
  high=min(high,.32)
  world=scene[np.linalg.norm(scene[:,:2]-xy,axis=1)>r*3.25]
  if placed:world=np.vstack([world,*placed])
  def move(name,pt,held=False,release=False):
   q=obs()['q']
   w=world
   if release:w=w[~((np.linalg.norm(w[:,:2]-dest,axis=1)<r*1.8)&(w[:,2]<=top+.01))]
   pt=pt+np.r_[offset,0]
   target=np.r_[pt+[0,0,.097],0,.70710678,.70710678,0]
   res=call('plan',q=q,world=w,target=target)
   if 'fail' in res:
    log('blocked',name=name,target=pt,reason=str(res['fail'])[:1400]);return False
   path=res['path']
   log('route',name=name,target=pt,n=len(path))
   tcp,axis=fk(path)
   record(scene,w,pt,tcp,held,False)
   if held:
    avoid=w[w[:,2]>table+.012]
    if release:avoid=avoid[~((np.linalg.norm(avoid[:,:2]-dest,axis=1)<r*2.3)&(avoid[:,2]<top+.018))]
    dist=cKDTree(avoid).query((tcp[:,None,:]-np.r_[offset,0]+axis[:,None,:]*np.linspace(-h*.15,grasp-table-.015,8)[None,:,None]).reshape(-1,3))[0].min()
    log("carry_clearance",distance=dist,radius=r)
    if dist<r+.01:return False
   record(scene,w,pt,tcp,held,True)
   for a in path:
    step(a,grip,name)
   for _ in range(12):
    if np.max(abs(obs()['q']-path[-1]))<.003:break
    step(path[-1],grip,name)
   log('arrival',name=name,q=obs()['q'],error=np.max(abs(obs()['q']-path[-1])))
   return True
  def hand(g):
   nonlocal grip
   grip=g;q=obs()['q']
   for _ in range(14):step(q,g,'close' if g>0 else 'open')
  barrier=world[(abs(world[:,1]-(xy[1]+dest[1])/2)<.115)&(world[:,2]>table+h)&(world[:,0]>.28)]
  if len(barrier):
   side=np.percentile(barrier[:,0],2)-r*4.5
   if not move('entry',np.r_[side,xy[1],grasp+.12]):return 'entry blocked'
  if not move('approach',np.r_[xy,grasp+.076]) or not move('grasp',np.r_[xy,grasp]):return 'unreachable'
  hand(1)
  if not move('lift',np.r_[xy,min(high,grasp+.125)],True):return 'lift blocked'
  x=obs();m=call('plan',**{k:v for k,v in x.items() if k!='rgb'})
  p=unproject(x,m['z']);near=(np.linalg.norm(p[:,:,:2]-xy,axis=2)<r*1.4)&(m['z']>0)
  remain=np.sum(near&(p[:,:,2]>table+.01)&(p[:,:,2]<table+h*.55))
  elevated=np.sum(near&(p[:,:,2]>table+h)&(p[:,:,2]<table+h*1.7))
  log('holding',remain=remain,elevated=elevated)
  if remain>60 or elevated<20:return 'lift unconfirmed'
  centerline=world[((world[:,2]>table+h)&(world[:,0]>.28))&(abs(world[:,1]-(xy[1]+dest[1])/2)<.12)]
  if len(centerline):
   via=np.percentile(centerline[:,0],2)-r*5.1
   if not move('bypass',np.r_[via,xy[1]*.92,grasp+.105],True):return 'bypass blocked'
   if not move('corner',np.r_[via,dest[1],grasp+.105],True):return 'corner blocked'
  high=landing+.055
  if not move('cross',np.r_[dest,high],True) or not move('lower',np.r_[dest,landing],True,True):return 'transfer blocked'
  hand(-1)
  if not move('retreat',np.r_[dest,landing+.10],False,True):return 'retreat blocked'
  taken=scene[(np.linalg.norm(scene[:,:2]-xy,axis=1)<r*3.25)&(scene[:,2]>table+.007)]
  placed.append(taken+np.r_[dest-xy,top-table])
  scene=world
 return 'released'
