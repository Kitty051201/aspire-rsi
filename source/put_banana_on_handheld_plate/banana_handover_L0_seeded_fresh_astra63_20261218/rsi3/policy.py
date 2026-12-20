from sensor import *
from scipy.spatial import cKDTree
class Stop(Exception):pass
def policy(state,observe,move,report,record):
 def q():return state.joint_positions['primary']
 def tcp():return state.end_effector_poses['primary'].position
 def step(dest,phase):
  nonlocal state
  state=move(np.r_[np.clip((dest-q())/.05,-1,1),grip],phase)
 def see(first):
  p,map3,masks,boxes=perception(observe()[0],q(),['banana','plate','hand','apple'] if first else ['plate','hand'])
  result={}
  for tag,ms in masks.items():
   choices=[]
   for score,m in ms:
    y,x=np.where(m);cloud=p[m]
    if np.linalg.norm(np.median(cloud,0))>1.:continue
    confidence=max([s for k,s,(a,b,c,d) in boxes if tag in k and a<x.mean()<c and b<y.mean()<d]+[0])
    if score>.22 or confidence>.4:choices.append((score+confidence,cloud))
   if choices:result[tag]=max(choices,key=lambda z:z[0])[1]
  if 'plate' not in result or first and 'banana' not in result:raise Stop('recognition')
  return result,map3
 def plan(goal,rot,phase,held=False):
  nonlocal state
  target=goal-rot[:,2]*.097
  record(accepted=scene,exclusions=scene,goal=goal)
  rep=rpc(q=q(),scene=scene,pos=target,quat=np.roll(R.from_matrix(rot).as_quat(),1))
  info=dict(phase=phase,goal=goal,rot=rot,fk=rep['initial'],tcp=tcp());report.append(info)
  if 'failed' in rep:
   info['error']=str(rep['failed']);print('infeasible',info);return False
  path=rep['path'];mats=rep['mats'];route=mats[:,:3,3]+.097*mats[:,:3,2]
  record(candidate=route);info['route']=route
  if held:
   swept=route[:,None,:]+payload@np.transpose(mats[:,:3,:3],(0,2,1))
   if np.min(cKDTree(scene).query(swept.reshape(-1,3))[0])<.011:
    info['error']='payload';return False
  record(selected=route)
  print('execute',phase,len(path),tcp(),goal)
  j=0
  for k in range(245 if phase in ("approach","bypass") else 145):
   while j<len(path)-1 and np.max(abs(path[j]-q()))<.046:j+=1
   if held and j==len(path)-1 and np.linalg.norm(tcp()-goal)<.009:break
   if j==len(path)-1 and np.max(abs(path[j]-q()))<.003:break
   step(path[j],phase)
  print('arrived',tcp())
  info.update(end=tcp(),iterations=k)
  return np.linalg.norm(tcp()-goal)<.016
 grip=-1
 items,world=see(True)
 banana=items['banana']
 table=round(float(np.median(world[(world[:,0]>.1)&(abs(world[:,1])<.45),2])),3)
 z=world[:,2];bins,counts=np.unique(np.round(z,2),return_counts=True);table=bins[counts.argmax()]
 banana=banana[banana[:,2]>table+.005]
 center=np.median(banana,axis=0)
 axis=np.linalg.eigh(np.cov(banana[:,:2].T))[1][:,-1]
 if axis[1]<0:axis=-axis
 local=banana[np.abs((banana[:,:2]-center[:2])@axis)<.013]
 if len(local)<8:raise Stop('sparse')
 grasp=np.r_[np.mean(np.percentile(local[:,:2],[3,97],axis=0),0),table+max(.012,(np.percentile(local[:,2],95)-table)*.45)]
 rot=R.from_euler('z',np.arctan2(axis[1],axis[0])).as_matrix()@np.diag([1,-1,-1])
 report.append(dict(grasp=grasp,table=table,center=center))
 def obstacles(world):
  a=world[(world[:,2]>table+.009)&(world[:,0]>.06)]
  return a[cKDTree(banana).query(a)[0]>.025]
 scene=obstacles(world)
 plate0=items['plate']
 pc=np.median(plate0,axis=0)
 side=grasp[:2]-pc[:2];side/=np.linalg.norm(side)
 # Conservative envelope of moving plate near direct route
 corridor=np.linspace(tcp(),grasp+[0,0,.095],60)
 risk=cKDTree(plate0).query(corridor)[0].min()<.14
 if risk:
  bypass=np.r_[tcp()[:2]+side*.14,max(tcp()[2],pc[2]+.1)]
  if not plan(bypass,rot,'bypass'):raise Stop('bypass')
 for tilt in [0,.16,.29]:
  rr=R.from_euler('y',-tilt).as_matrix()@rot
  if plan(grasp+[0,0,.095],rr,'approach') and plan(grasp,rr,'grasp'):break
 else:raise Stop('unreachable')
 grip=1;dest=q().copy()
 for _ in range(17):step(dest,'close')
 payload=(banana[::8]-grasp)@rr
 if not plan(grasp+[0,0,.14],rr,'lift',True):raise Stop('lift')
 items,world=see(False)
 plate=items['plate']
 goal=np.median(plate,axis=0)
 goal[2]=np.percentile(plate[:,2],95)+max(.084,np.ptp(banana[:,2])+.035)
 scene=obstacles(world)
 scene=scene[cKDTree(tcp()+payload@rr.T).query(scene)[0]>.031]
 if not plan(goal,rr,'handover',True):raise Stop('handover')
 grip=-1;dest=q().copy()
 for _ in range(30):step(dest,'release')
 raise Stop('missed')
