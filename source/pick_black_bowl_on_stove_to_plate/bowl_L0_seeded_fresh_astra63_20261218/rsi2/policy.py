from client import *
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import cKDTree
norm=np.linalg.norm
def identify_pot(pots,x,floor):
 # Look for a cup-like rim above a locally raised, low, horizontal appliance.
 # Normalize support measurements by observed rim radius.
 pool=x[np.isfinite(x[:,:,2])]
 pairs=[]
 for score,box,y,a,b in pots:
  upper=y[y[:,2]>b[2]-.008]
  if len(upper)<10:continue
  lo,hi=np.percentile(upper,[1,99],axis=0);center=(lo+hi)/2;center[2]=b[2]+.001
  radius=np.mean(hi[:2]-lo[:2])/2
  if radius<.016 or radius>.14:continue
  aspect=np.min((hi-lo)[:2])/np.max((hi-lo)[:2])
  d=np.linalg.norm(pool[:,:2]-center[:2],axis=1)/radius
  surround=pool[(d>1.15)&(d<1.9)]
  if len(surround)<16:continue
  z=(surround[:,2]-floor)/radius
  rim=(center[2]-floor)/radius
  select=(z>.13)&(z<1.2)&(rim-z>.42)&(rim-z<1.8)
  raised=np.mean(select)
  angular=np.arctan2(*(surround[select,:2]-center[:2]).T)
  coverage=np.count_nonzero(np.histogram(angular,bins=12,range=(-np.pi,np.pi))[0]>=2)/12
  value=score*.25+aspect*.45+raised+coverage-.45*max(0,rim-2.5)-.4*max(0,1-rim)
  pairs.append((value,center,radius,aspect,raised,coverage,rim))
 return sorted(pairs,key=lambda p:-p[0])

def perception(rgb,x,note):
 d,m=semantics(rgb)
 note('detections',dino=d,sam={k:[(s,b) for s,b,a in v] for k,v in m.items()})
 h,w=rgb.shape[:2]
 def candidates(k):
  items=m[k].copy()
  for lab,conf,box in d:
   if k not in lab:continue
   l,t,r,b=np.rint(box).astype(int);a=np.zeros((h,w),bool);a[max(t,0):b,max(l,0):r]=True
   items.append((conf*.8,box,a))
  for score,box,mask in items:
   y=x[mask];y=y[np.isfinite(y[:,0])]
   if len(y)<50:continue
   a,b=np.percentile(y,[2,98],axis=0)
   yield score,box,y,a,b
 pots=list(candidates('bowl'));plates=list(candidates('plate'))
 if not pots:return
 floor=np.median(x[:,:,2][np.isfinite(x[:,:,2])])
 ranked=identify_pot(pots,x,floor)
 note('local support verification',ranked=ranked)
 if not ranked or ranked[0][0]<1.:return
 _,center,radius,*_=ranked[0]
 # SAM can label the same shallow dish as either bowl or plate under blur.
 dishes=[]
 for conf,box,points,l,u in plates+pots:
  delta=u-l;d=min(delta[:2]);span=max(delta[:2])
  if not (d>1.8*radius and span<6*radius and d/span>.65):continue
  if not (.002<u[2]-floor<.35*d and u[2]-l[2]<.28*d):continue
  if np.mean(points[:,2]>floor+.002)<.35:continue
  midpoint=(l+u)/2
  distance=norm(points[:,:2]-midpoint[:2],axis=1)
  edges=points[distance>.36*d]
  concavity=np.percentile(edges[:,2],80)-np.median(points[:,2]) if len(edges) else 0
  metric=conf+.4*d/span+min(.25,concavity/d*4)
  dishes.append((metric,l,u))
 if not dishes:return
 _,l,u=max(dishes,key=lambda z:z[0])
 plate=(l+u)/2;plate[2]=u[2]
 note('estimates',bowl=center,radius=radius,plate=plate,table=floor)
 if radius<.016 or norm(plate-center)<radius:return
 return center,radius,plate,floor
def execute(robot,step,capture,note,graph):
 def scan(label):
  s=robot();rgb,depth,K,T=capture(label)[0]
  result=rpc('map',q=s['q'],base=s['base'],K=K,T=T,depth=depth)
  note(label,stats=str(result['stats']),tcp=s['tcp'],width=s['width'],gain=s['gain'])
  return rgb,result['x'],result['hand']
 rgb,x,hand=scan('initial')
 s=robot();trans=hand[:3,:3].T@(s['tcp']-hand[:3,3]);rot=hand[:3,:3].T@s['R']
 res=perception(rgb,x,note)
 if res is None:return 'unrecognized'
 bowl,r,plate,table=res
 xyz=x.reshape(-1,3);xyz=xyz[(xyz[:,2]>table+.004)&(xyz[:,2]<.65)&(xyz[:,0]>.03)&(xyz[:,0]<1.15)&(abs(xyz[:,1])<.57)]
 local=norm(xyz[:,:2]-bowl[:2],axis=1)
 support=np.percentile(xyz[(local>r)&(local<1.7*r),2],45) if np.any((local>r)&(local<1.7*r)) else table
 height=np.clip(bowl[2]-support,.55*r,1.6*r)
 env=xyz[~((local<r+.018)&(xyz[:,2]<bowl[2]+.01)&(xyz[:,2]>support-.005))]
 high=env[env[:,2]>bowl[2]+.03]
 graph.update(points=xyz,stamp=0)
 angle=np.arctan2(bowl[1],bowl[0])
 axis=np.array([np.cos(angle),np.sin(angle),0])
 grasp=bowl-axis*(r-.004)-[0,0,.016]
 H=Rot.from_euler('z',angle+np.pi/2).as_matrix()@np.diag([1.,-1.,-1.])
 targetR=H@rot
 carry=plate.copy();carry[2]+=height+.028
 place=grasp+carry-bowl
 tall=high[(high[:,0]>min(bowl[0],plate[0]))&(high[:,0]<max(bowl[0],plate[0]))]
 z=max(grasp[2],place[2])+.108
 route=[]
 if len(tall):
  low,up=np.percentile(tall,[1,99],0)
  margin=r+.036
  route=[np.array([min(grasp[0],low[0]-margin-r),plate[1],z])]
  graph['exclusions']=[(low-margin-(bowl-grasp),up+margin-(bowl-grasp))]
 note('plan setup',grasp=grasp,place=place,via=route,height=height,npoints=len(env))
 def command(p,R,g):
  state=robot()
  u=np.r_[p-state['tcp'],Rot.from_matrix(R@state['R'].T).as_rotvec()]
  a=np.clip(u/np.maximum(state['gain'],1e-5),-1.,1.)
  step(np.r_[a,g])
 def move(name,target,g,holding=False):
  st=robot();obs=env
  if name in ('pick','lift'):obs=env[~((norm(env[:,:2]-bowl[:2],axis=1)<r+.042)&(env[:,2]<=support+.012))]
  if name=='place':obs=env[~((norm(env[:,:2]-plate[:2],axis=1)<r+.035)&(env[:,2]<=plate[2]+.004))]
  graph.update(target=target,candidate=[],accepted=[])
  try:p=rpc('plan',q=st['q'],xyz=obs,target=target-H@trans,quat=np.roll(Rot.from_matrix(H).as_quat(),1))
  except RuntimeError as ex:
   if 'feasible' not in str(ex) and 'plan' not in str(ex).lower():raise
   note('planning_failed',name=name,error=str(ex)[:900]);return False
  paths=p['poses'];pts=paths[:,:3,3]+paths[:,:3,:3]@trans
  graph['candidate']=pts
  note('candidate',phase=name,route=pts,target=target)
  if holding:
   center=pts+paths[:,:3,:3]@(H.T@(bowl-grasp))
   obstacle=obs[obs[:,2]>max(support,plate[2])+.014]
   if len(obstacle):
    tree=cKDTree(obstacle[:,:2])
    for c,L in zip(center,tree.query_ball_point(center[:,:2],r+.014)):
     if any(c[2]-height-.006<obstacle[j,2]<c[2]+.012 for j in L):
      note('payload blocked',at=c);return False
  graph.update(accepted=pts,candidate=[])
  note(name,accepted=pts,goal=target)
  for i in range(1,len(paths)):
   a=robot()
   mat=paths[i,:3,:3]@rot
   if norm(pts[i]-a['tcp'])<.007 and norm(mat-a['R'])<.06:continue
   for _ in range(6):
    a=robot();v=pts[i]-a['tcp'];w=Rot.from_matrix(mat@a['R'].T).as_rotvec()
    command(a['tcp']+v/max(1,norm(v)/.016),Rot.from_rotvec(w/max(1,norm(w)/.09)).as_matrix()@a['R'],g)
    if norm(v)<.017 and norm(w)<.10:break
  for _ in range(5):command(target,targetR,g)
  a=robot();note(name+'_end',actual=a['tcp'],width=a['width'])
  return norm(a['tcp']-target)<.013
 start=grasp.copy();start[2]=z
 if not move('approach',start,-1) or not move('pick',grasp,-1):return 'unreachable_pick'
 capture('pick')
 for _ in range(14):command(grasp,targetR,1)
 if not move('lift',start,1,True):return 'lift_failed'
 _,y,_=scan('lift_check')
 expected=start+bowl-grasp
 lifted=y[(norm(y[:,:,:2]-expected[:2],axis=2)<r+.009)&(y[:,:,2]>expected[2]-height-.025)&(y[:,:,2]<expected[2]+.02)]
 note('lift evidence',points=len(lifted))
 if len(lifted)<max(15,.15*len(x[(norm(x[:,:,:2]-bowl[:2],axis=2)<r)&(x[:,:,2]>support+.008)])):return 'lost'
 end=place.copy();end[2]=z
 for p in route+[end]:
  if not move('transfer',p,1,True):return 'transfer_failed'
 if not move('place',place,1,True):return 'place_failed'
 capture('release')
 for _ in range(20):command(place,targetR,-1)
 return 'goal_not_reached'
