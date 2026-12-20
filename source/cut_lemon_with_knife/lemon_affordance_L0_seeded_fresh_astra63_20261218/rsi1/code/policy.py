import numpy as np,requests,base64,cv2,os,json
from scipy.spatial.transform import Rotation
from cap_harness.providers.wire import encode_numpy,decode_numpy
def detect(rgb):
 png=cv2.imencode('.png',rgb[:,:,::-1])[1].tobytes()
 boxes=requests.post('http://127.0.0.1:12612/',data=png,timeout=90).json()
 sam=requests.post('http://127.0.0.1:12614/segment',json=dict(image_base64=base64.b64encode(png).decode(),text_prompt='knife'),timeout=90).json()['results']
 masks=[np.frombuffer(base64.b64decode(x.pop('mask_base64')),dtype=bool).reshape(x['shape']) for x in sam]

 return boxes,sam,masks
def lift(a,z,j='0'):
 K=a['K'+j];y,x=np.indices(z.shape)
 xyz=np.stack([(x+.5-K[0,2])/K[0,0],(y+.5-K[1,2])/K[1,1],np.ones_like(x)],-1)*z[:,:,None]
 return xyz@Rotation.from_quat(np.roll(a['quat'+j],-1)).as_matrix().T+a['pos'+j]

def estimate(a,filtered,report):
 b,s,m=detect(a['rgb0'])
 z=filtered['clean0']
 cloud=lift(a,z)
 table=float(np.median(cloud[z>0,2]))
 def score(i):
  x,y=np.nonzero(m[i])
  if not len(x):return 0
  return s[i]['score']*max([conf*np.mean((x>t)&(x<v)&(y>l)&(y<u)) for (l,t,u,v),conf in zip(b['boxes'],b['scores'])]+[0])
 if not m or max(map(score,range(len(m))))<.045:return
 i=max(range(len(m)),key=score)
 valid=m[i]&(z>0)&(cloud[:,:,2]>table+.003)
 p=cloud[valid]
 report.update(dino_sam_confidence=score(i),mask_count=int(m[i].sum()),filtered_count=len(p),support=table)
 if len(p)<40:return
 xy=p[:,:2]
 axis=np.linalg.eigh(np.cov(xy.T))[1][:,-1]
 t=xy@axis
 lo,hi=np.percentile(t,[1,99])
 frac=(t-lo)/(hi-lo)
 # The handle rises above the flat blade. Use the taller end and take its middle.
 top=[np.percentile(p[test,2],75) for test in (frac<.34,frac>.66)]
 if top[0]>top[1]:frac=1-frac
 chosen=(frac>.70)&(frac<.90)
 if chosen.sum()<12:return
 area=p[chosen]
 axis=np.linalg.eigh(np.cov(p[frac>.62,:2].T))[1][:,-1]
 if axis[0]<0:axis=-axis
 n=np.array([-axis[1],axis[0]])
 center=axis*np.median(area[:,:2]@axis)+n*np.mean(np.percentile(area[:,:2]@n,[4,96]))
 height=np.percentile(area[:,2],90)-table
 report.update(handle_center=center.tolist(),height=height,axis=axis.tolist(),end_z=top)
 return center,axis,height,table,p
def plan(q,target,axis,scene,log):
 theta=np.arctan2(axis[1],axis[0])
 quat=np.roll(Rotation.from_euler('ZX',[theta,np.pi]).as_quat(),1)
 payload=dict(model='panda',arm='primary',base_frame='robot_base',joint_names=dict(primary=['panda_joint'+str(i) for i in range(1,8)]),joint_positions=dict(primary=q.tolist()),base_transforms=dict(primary=np.eye(4).tolist()),end_effector_links=dict(primary='panda_hand'),target=dict(type='pose',position=target.tolist(),quaternion_wxyz=quat.tolist(),frame='robot_base'),voxel_size_m=.008,scene_points_base64=encode_numpy(scene.astype(np.float32)),interpolation_dt_s=.025)
 r=requests.post('http://127.0.0.1:12618/plan',json=payload,timeout=300)
 if r.status_code==422:
  log.update(rejected=r.text[:1500]);return
 r.raise_for_status()
 return decode_numpy(r.json()['joint_positions_base64'])
def policy(a,filtered,report,record):
 est=estimate(a,filtered,report)
 if est is None:return 'no_detection'
 xy,axis,height,table,p=est
 world=filtered['map']
 world=world[(world[:,2]>table-.015)&(world[:,0]>.12)&(world[:,0]<1.15)&(np.abs(world[:,1])<.65)]
 report['phases']=[]
 for phase,dz in [('approach',height+.105),('grasp',max(.008,height*.49))]:
  dest=np.r_[xy,table+dz+.0934]
  # Allow fingertip approach near handle only, leaving other obstacles intact.
  exclude=(np.linalg.norm(world[:,:2]-xy,axis=1)<.091)&(world[:,2]<table+height+.012)&(phase=='grasp')
  log=dict(phase=phase,goal=dest.tolist(),world=len(world),excluded=int(exclude.sum()))
  report['phases'].append(log)
  traj=plan(a['q'],dest,axis,world[~exclude],log)
  record(world[~exclude],world[exclude],p,dest,traj,phase)
  if traj is None:return 'planning_failed'
  log.update(points=len(traj),last=traj[-1].tolist())
  print(log,flush=True)
  k=0
  for _ in range(270):
   q=a['q']
   while k<len(traj)-1 and abs(traj[k]-q).max()<.05:k+=1
   if k==len(traj)-1 and abs(traj[k]-q).max()<.008:break
   a=yield phase,np.r_[np.clip((traj[k]-q)/.05,-1,1),-1.]
  log['residual']=float(abs(a['q']-traj[-1]).max())
  if log['residual']>.015:return 'tracking_failed'
 for j in range(35):
  a=yield 'close',np.r_[np.clip((traj[-1]-a['q'])/.05,-1,1),1.]
 return 'no_bilateral_contact'

