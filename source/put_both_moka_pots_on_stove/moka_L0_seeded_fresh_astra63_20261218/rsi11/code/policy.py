from sensing import *
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import label,binary_dilation
from scipy.spatial import cKDTree
def components(p,size=.009):
 a=np.floor(p[:,:2]/size).astype(int);a-=a.min(0)
 b=np.zeros(a.max(0)+1,bool);b[tuple(a.T)]=1
 tags,n=label(binary_dilation(b))
 ix=tags[tuple(a.T)]
 return [p[ix==j] for j in range(1,n+1) if np.sum(ix==j)>25]
def perceive(a,log):
 xyz,pts,cnt=scan(a)
 rgb=a[0];dino=call(12612,rgb)
 sam=call(12614,rgb,['coffee maker','stove','moka pot','bottle','box'])
 z=xyz[:,:,2];finite=np.isfinite(z)
 table=np.bincount(np.round((z[finite]+2)*1000).astype(int)).argmax()/1000-2
 p=xyz[finite&(xyz[:,:,0]>.21)&(z>table+.009)]
 groups=components(p)
 log('map',cnt,table,[(r[0],round(r[1],2),np.round(r[2])) for r in dino if r[1]>.22],[(k,round(s,2),int(m.sum())) for k,s,m in sam])
 pots=[];stoves=[]
 for g in groups:
  lo,hi=np.percentile(g,[1,99],axis=0);span=hi-lo;h=hi[2]-table
  if h<.008:continue
  center=(lo+hi)/2
  if max(span[:2])>.15 and h<max(span[:2])*.5:
   stoves.append((np.prod(span[:2]),g));continue
  if len(g)<200:continue
  top=g[g[:,2]>table+h*.91]
  if len(top)<15:continue
  xy=np.median(top[:,:2],0)
  near=(np.linalg.norm(xyz[:,:,:2]-xy,axis=-1)<.045)&(z>table+.04)
  score=max([s*np.sum(near&m)/max(1,near.sum()) for k,s,m in sam if k in ('moka pot','coffee maker')]+[0])
  y,x=np.where(near)
  if len(x):
   score+=max([s for k,s,(x0,y0,x1,y1) in dino if 'moka' in k and x0<x.mean()<x1 and y0<y.mean()<y1]+[0])
  log('component',len(g),center,span,xy,score)
  if .6<h/max(span[:2])<2.3 and min(span[:2])>.032:
   pots.append((score,xy,h,g))
 if not stoves or len(pots)<2:return
 g=max(stoves,key=lambda x:x[0])[1]
 lo,hi=np.percentile(g,[2,98],axis=0);h=np.percentile(g[:,2],88)
 stove=(lo+hi)/2;stove[2]=h
 pair=min(((a,b) for a in pots for b in pots if a is not b),key=lambda ab:abs(np.log(ab[0][2]/ab[1][2]))+np.linalg.norm(np.ptp(ab[0][3],axis=0)-np.ptp(ab[1][3],axis=0))*3-sum(t[0] for t in ab))
 log('targets',stove,lo,hi,[(x,y,h) for x,y,h,g in pair])
 return table,stove,hi-lo,sorted(pair,key=lambda a:a[1][0],reverse=True),pts
def matrices(q):return Rot.from_quat(q[:,[1,2,3,0]]).as_matrix()
def run(state,step,snap,log,route):
 call(12618,'reset')
 t,q,tcp,R,_=state()
 p0,q0=call(12618,'fk',q)
 R0=matrices(q0)[0]
 off=R0.T@(tcp-p0[0]);tool=R0.T@R
 log('calibration',off,tool)
 result=perceive(snap(),log)
 if result is None:return 'recognition'
 table,stove,dimensions,pots,points=result
 neutral=Rot.from_euler('z',-.55).as_matrix()@np.diag([1.,-1,-1])
 down=neutral
 grip=-1
 def servo(p,r,limit=.018):
  t,q,x,m,f=state()
  dp=(p-x);a=Rot.from_matrix(r@m.T).as_rotvec()
  delta=np.r_[dp*min(1.65,limit/max(1e-6,np.linalg.norm(dp))),a*min(1.3,.13/max(.00001,np.linalg.norm(a)))]
  step(np.r_[delta/2,grip])
 def go(tag,p,held=False,retries=3):
  t,q,x,m,f=state()
  goal=p-down@off
  log('plan',tag,p,x,grip)
  quat=Rot.from_matrix(down).as_quat()[[3,0,1,2]]

  path,error=call(12618,'plan',q,world,goal.tolist(),quat.tolist())
  if path is None:
   log('rejected',error)
   return retries>0 and go(tag,p,held,retries-1)
  pos,quats=call(12618,'fk',path)
  mats=matrices(quats);tcp=pos+mats@off
  exclusions=[(v,radius+.005) for v in tall[::15]] if held else []
  route(world,tcp,p,False,cache,exclusions)
  if tag in ('cross','bypass') and abs(x[1]-p[1])>.12 and np.max(tcp[:,0])>edge+.07:
    log('bypass excursion')
    return retries>0 and go(tag,p,held,retries-1)
  if held:
   tree=cKDTree(world)
   for v in tcp[::2]:
    dist,idx=tree.query(g[::3]+v-pick,distance_upper_bound=.005)
    if np.min(dist)<.005:
     log('hit',world[idx[np.argmin(dist)]],g[::3][np.argmin(dist)])
     log('payload conflict',v);return retries>0 and go(tag,p,held,retries-1)

  if tag in ("grasp","lift","lower","retreat"):
   n=int(np.ceil(np.linalg.norm(x-p)/(.004 if tag=="grasp" else .006)))
   if np.max(np.linalg.norm(tcp[:,:2]-p[:2],axis=1))>.035:
    log('lateral excursion')
    return retries>0 and go(tag,p,held,retries-1)
   route(world,np.linspace(x,p,n+1),p,True,cache,exclusions)
   for u in np.linspace(0,1,n+1):servo(x*(1-u)+p*u,down@tool,.008)
   tcp=tcp[-1:]
  else:route(world,tcp,p,True,cache,exclusions)
  k=0
  for i in range(1,len(tcp)):
   if np.linalg.norm(tcp[i]-tcp[k])<.014 and np.linalg.norm(mats[i]-mats[k])<.115 and i<len(tcp)-1:continue
   n=max(1,int(np.ceil(np.linalg.norm(tcp[i]-tcp[k])/.018)))
   for j in range(n):servo(tcp[i],mats[i]@tool,.022)
   k=i
  for _ in range(29):
   if np.linalg.norm(state()[2]-p)<.002 and np.linalg.norm(state()[3]-down@tool)<.03:break
   servo(p,down@tool,.018 if tag=="approach" else .013)
  log('arrive',state()[2],state()[4])
  return np.linalg.norm(state()[2]-p)<.009
 cache=0
 world=points[(points[:,0]>.16)&(points[:,2]>table-.018)]
 # residual wrist-camera mount in hand-local coordinates
 hlocal=(world-p0[0])@R0
 world=world[~((abs(hlocal[:,0])<.045)&(abs(hlocal[:,1])<.12)&(abs(hlocal[:,2])<.038))]
 for i,(_,xy,height,g) in enumerate(pots):
  tilt=np.clip((np.linalg.norm(xy)-.75)*3.6,0,.19)
  down=Rot.from_euler('y',-tilt).as_matrix()@neutral
  depth=np.percentile(g[:,2],99.8)-table-.006
  radius=np.percentile(np.linalg.norm(g[:,:2]-xy,axis=1),97)+.005
  z=table+height+.073
  log('estimate',radius,height,depth)
  pick=np.r_[xy,table+depth]
  place=stove.copy();place[0]+=dimensions[0]*(.09+(1-2*i)*.17);place[2]+=depth+.014+i*.026
  world=world[(np.linalg.norm(world[:,:2]-xy,axis=1)>radius)|(world[:,2]<table+.006)]
  world=world[(cKDTree(g).query(world)[0]>.015)|(world[:,2]<table+.005)]
  tall=world[world[:,2]>table+height+.035]
  side=np.percentile(tall[:,0],4) if len(tall) else xy[0]
  edge=max(.29,side-radius-.132)
  if i==0:
   if not go('enter',np.r_[edge+.027,xy[1],max(z,state()[2][2])]):return 'entry plan'
  else:
   if not go('clear stove',np.r_[edge,stove[1],bridge]):return 'return path'
   if not go('cross',np.r_[edge,(stove[1]+xy[1])*.5,bridge]):return 'crossing'
  if not go('approach',np.r_[xy,z]) or not go('grasp',pick):return 'pick plan'
  grip=1
  for _ in range(11):servo(pick,down@tool)
  log('closed',state()[4])
  if not go('lift',np.r_[xy,z],True):return 'lift plan'
  xyz,measured,cnt=scan(snap())
  support=np.sum((np.linalg.norm(xyz[:,:,:2]-state()[2][:2],axis=-1)<radius)&(xyz[:,:,2]>max(table+height+.01,state()[2][2]-depth-.025))&(xyz[:,:,2]<state()[2][2]))
  log('hold',support,cnt)
  if i:
   cache=state()[0]
   on_stove=measured[(np.linalg.norm(measured[:,:2]-stove[:2],axis=1)<dimensions[0]*.59)&(measured[:,2]>stove[2]+.009)]
   log('updated map',len(on_stove),cnt)
   world=np.vstack([world,on_stove])
   seen=xyz[(np.linalg.norm(xyz[:,:,:2]-stove[:2],axis=-1)<dimensions[0]*.49)&(xyz[:,:,2]>stove[2]+height*.85)]
   if len(seen)>10:
    knob=np.median(seen[seen[:,2]>np.max(seen[:,2])-.015],0)
    width=np.percentile(g[:,0],99)-np.percentile(g[:,0],1)
    place[0]=max(stove[0]-.144*dimensions[0],min(place[0],knob[0]-max(width+.022,dimensions[0]*.38)))
    log('observed knob',knob,place)
  if support<12:return 'unconfirmed hold'
  down=neutral
  block=world[(world[:,2]>z-depth-.02)&(world[:,1]<xy[1])&(world[:,1]>place[1])]
  bridge=z+height*.86
  if len(block):
   for yy in (xy[1],(xy[1]+place[1])*.5,place[1]):
    if not go('bypass',np.array([edge,yy,bridge]),True):return 'bypass'
  if not go('carry',np.r_[place[:2],bridge],True) or not go('lower',place,True):return 'delivery plan'
  grip=-1
  for _ in range(12):servo(place,down@tool)
  if not go('retreat',np.r_[place[:2],z]):return 'retreat'
  if not i:world=np.vstack([world,g+place-pick])
 return 'goal absent'
