from api import *
from scipy.spatial import cKDTree
def fit(cam,r):
 a,b=detect(cam.rgb)
 candidates=[]
 for m,s in zip(b['masks'],b['scores']):
  y,x=np.where(m)
  if len(x)<60:continue
  score=max([0]+[float(c)*np.mean((x>=l)&(x<=u)&(y>=t)&(y<=d)) for (l,t,u,d),c in zip(a['box'],a['scores'])])
  candidates.append((float(s)+score,m))
 if not candidates:return
 m=max(candidates,key=lambda v:v[0])[1]
 cloud=r['cloud'];plane=np.median(cloud[:,2])
 p=r['pts'][m&(r['depth']>0)&(r['pts'][:,:,2]>plane+.007)]
 if len(p)<80:return
 p=p[np.abs(p[:,2]-np.median(p[:,2]))<.08]
 if len(p)<80:return
 axis=np.linalg.eigh(np.cov(p[:,:2].T))[1][:,-1]
 x=p[:,:2]@axis
 if np.median(x)>(x.min()+x.max())/2:axis=-axis;x=-x
 y=p[:,:2]@np.array([-axis[1],axis[0]])
 x0,x1=np.percentile(x,[1,99])
 # Robust shaft axis from the shaft beyond the wide head
 shaft=(x>x0+.38*(x1-x0))&(x<x0+.9*(x1-x0))
 if shaft.sum()>30:
  w=np.linalg.eigh(np.cov(p[shaft,:2].T))[1][:,-1]
  if abs(w@axis)>.94:axis=w*np.sign(w@axis)
 cross=np.array([-axis[1],axis[0]])
 x=p[:,:2]@axis;y=p[:,:2]@cross
 peak=np.percentile(p[:,2],98)
 high=p[:,2]>peak-.002
 middle=np.median(x[high]);rad=(peak-plane)/2
 neck=middle+rad+.0085
 band=(abs(x-neck)<.012)
 if band.sum()<8:return
 yy=np.mean(np.percentile(y[band],[3,97]))
 h=np.percentile(p[band,2],90)
 target=np.r_[axis*neck+cross*yy,h-.014]
 rot=np.array([[axis[0],-cross[0],0],[axis[1],-cross[1],0],[0,0,-1]])
 print('neck',target,'rad',rad,'above',h-plane,'end',x.max()-neck,'bands',band.sum())
 mask=cKDTree(p).query(cloud)[0]<.014
 samples=[target,target-.005*rot[:,0],target+.005*rot[:,0]]
 mask |= (cloud[:,2]<plane+.009)&(np.linalg.norm(cloud[:,:2]-target[:2],axis=1)<.08)
 return samples[0],rot,cloud,mask,rad,m,samples
def plan(q,cloud,target,rot):
 return rpc(12418,q=q,cloud=cloud,pos=target-rot[:,2]*.0934,quat=np.roll(Rotation.from_matrix(rot).as_quat(),1),seed=42)

def state(o):
 s=o.robot_state
 return s.joint_positions['primary'],s.end_effector_poses['primary'].position
def execute(o,step,report):
 q,pos=state(o);cam=o.cameras['agentview']
 r=sense(cam,q)
 found=fit(cam,r)
 if found is None:return 'no hammer'
 target,rot,cloud,mask,rad,selection,samples=found
 report('perception',dict(target=target,radius=rad,valid=int(r['valid']),self_removed=int(r['robot']),surface_points=len(cloud),excluded_contact_points=int(mask.sum())),dict(cloud=cloud,mask=mask,selection=selection))
 for phase,goal,obs in [('approach',target+[0,0,rad+.065],cloud),*[('grasp'+str(k),t,cloud[~mask]) for k,t in enumerate(samples)]]:
  q,pos=state(o)
  for angle in [1,-1]:
   R=rot@np.diag([angle,angle,1])
   a=plan(q,obs,goal,R)
   if 'route' in a:break
   print(str(a['failed'])[:350])
  if 'route' not in a:
   if phase=='approach':return 'no route '+phase
   continue
  route=a['route']
  report(phase,dict(goal=goal,orientation=R,waypoints=len(route)),dict(route=route))
  j=0
  for _ in range(250 if phase=="approach" else 70):
   q,pos=state(o)
   while j+1<len(route) and np.max(abs(route[j]-q))<.045:j+=1
   if j==len(route)-1 and (np.max(abs(route[-1]-q))<.002 or (phase.startswith("grasp") and np.linalg.norm(pos-goal)<.006)):break
   action=np.r_[np.clip((route[j]-q)*28,-1,1),-1.]
   o=step(action,phase)
  else:
   if phase=="approach":return 'tracking timeout'
   if np.linalg.norm(pos-goal)>.012:continue
  print('arrived',phase,state(o))
  if phase=='approach':continue
  q,_=state(o)
  for j in range(25):
   o=step(np.r_[np.clip((q-state(o)[0])*20,-1,1),1. if j<14 else -1.],('close' if j<14 else 'open')+phase)
 return 'candidates exhausted'

