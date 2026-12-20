"""Public observations only. Avoid robot contact with the whole plate and hand;
allow apple between fingers, then apple touching plate."""
from sense import decode,api,Rotation,np
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
def norm(x):return np.linalg.norm(x,axis=-1)
def rot(w):return Rotation.from_quat(np.roll(w,-1,axis=-1))
def locate(o):
 cam=o.cameras['agentview'];p=cam.camera_pose
 q=o.robot_state.joint_positions['primary']
 z,pts,xyz,boxes,masks=decode(q,cam.rgb,cam.depth_m,cam.intrinsics,p.position,p.quaternion_wxyz)
 hz,edges=np.histogram(xyz[z>0,2],bins=200,range=(-.2,.2))
 table=edges[hz.argmax()]+.001
 def select(kind):
  best=(-1,None)
  for t,conf,m in masks:
   if kind not in t:continue
   use=m&(z>0)&(xyz[:,:,0]>.05)&(xyz[:,:,0]<1.15)&(xyz[:,:,2]>table+.004)
   if use.sum()<80:continue
   y,x=np.where(use);a=xyz[use];a=a[norm(a-np.median(a,axis=0))<.12]
   if len(a)<70:continue
   if kind=="apple" and np.percentile(a[:,2],10)-table>np.ptp(a[:,2]):continue
   dino=max([s for k,s,(l,u,r,b) in boxes if ('red' if kind=='apple' else kind) in k and l<=np.mean(x)<=r and u<=np.mean(y)<=b]+[0])
   score=conf+dino
   if kind=='apple':
    red,green,_=cam.rgb[use].mean(0);score+=.4*('red' in t)+(red-green)/110
   if score>best[0]:best=(score,a)
  if best[1] is None:raise ValueError('missing '+kind)
  return best[1]
 a=select('apple');plate=select('plate')
 center=np.linalg.lstsq(np.c_[2*a,np.ones(len(a))],(a*a).sum(1),rcond=None)[0][:3]
 radius=np.median(norm(a-center))
 fit=least_squares(lambda x:norm(a-x[:3])-x[3],np.r_[center,radius],loss='soft_l1',f_scale=.003)
 center=fit.x[:3];radius=fit.x[3]
 high=np.percentile(a[:,2],98)
 if not .012<radius<.08:raise ValueError('uncertain shape')
 center[2]=table+.46*(high-table)
 landing=np.mean(np.percentile(plate,[2,98],axis=0),axis=0)
 landing[2]=np.percentile(plate[:,2],95)
 scene=pts[(pts[:,0]>.08)&(pts[:,2]>table-.008)&(norm(pts)<1.1)]
 # Keep the table except for local grasp support and robot mount.
 scene=scene[(norm(scene[:,:2]-center[:2])>radius+.045)|(scene[:,2]>high+.012)]
 return center,radius,landing,scene,table
def policy(observe,step,log,view):
 o=observe('initial')
 try:fruit,r,dest,world,table=locate(o)
 except ValueError as e:return str(e)
 h,w=api(12418,o.robot_state.joint_positions['primary'])
 tcp=o.robot_state.end_effector_poses['primary'].position
 offset=rot(w[0]).inv().apply(tcp-h[0])
 log('geometry',apple=fruit,radius=r,plate=dest,table=table,offset=offset)
 tree=cKDTree(world[world[:,2]>table+.018])
 quat=np.array([0.,.70710678,.70710678,0.])
 def move(label,goal,grip,loaded=False):
  nonlocal o
  q=o.robot_state.joint_positions['primary']
  result=api(12418,q,goal-rot(quat).apply(offset),quat,world)
  if isinstance(result,str):
   log(label,planner=result,goal=goal);return False
  path,(pp,ww)=result
  route=pp+rot(ww).apply(offset)
  clearance=float(tree.query(route)[0].min()) if loaded else None
  accept=not loaded or clearance>r+.005
  view(world,route,goal,accept,r if loaded else 0)
  log(label,goal=goal,accepted=accept,clearance=clearance,path=path,route=route)
  if not accept:return False
  idx=0
  for k in range(28 if label=="descend" else 110):
   q=o.robot_state.joint_positions['primary']
   while idx<len(path)-1 and np.max(abs(path[idx]-q))<.037:idx+=1
   diff=path[idx]-q
   if idx==len(path)-1 and np.max(abs(diff))<.0018:break
   o=step(np.r_[np.clip(diff/.05,-1,1),grip],label)
  log('arrival',phase=label,tcp=o.robot_state.end_effector_poses['primary'].position,opening=o.robot_state.gripper_positions['primary'])
  return norm(o.robot_state.end_effector_poses['primary'].position-goal)<(.78*r if label=="descend" else .012)
 def hold(label,grip,n):
  nonlocal o
  target=o.robot_state.joint_positions['primary']
  for k in range(n):o=step(np.r_[np.clip((target-o.robot_state.joint_positions['primary'])/.05,-1,1),grip],label)
  o=observe(label)
 grasp=fruit.copy();grasp[2]=max(table+.021,fruit[2]-.005)
 if not move('approach',grasp+[0,0,2.8*r],-1):return 'approach'
 if not move('descend',grasp,-1):return 'descend'
 hold('close',1,12)
 height=max(dest[2]+r+.065,fruit[2]+r*3)
 if not move('lift',np.r_[grasp[:2],height],1,True):return 'lift'
 o=observe('lift')
 # Visual holding check from elevated red pixels near the current TCP.
 cam=o.cameras['agentview'];p=cam.camera_pose
 z,_,_=api(12416,o.robot_state.joint_positions['primary'],cam.depth_m,cam.intrinsics,p.position,p.quaternion_wxyz,cam.rgb)
 y,x=np.indices(z.shape)
 xyz=(np.stack((x+.5,y+.5,np.ones_like(x)),axis=-1)@np.linalg.inv(cam.intrinsics).T*z[...,None])@rot(p.quaternion_wxyz).as_matrix().T+p.position
 red,green,blue=cam.rgb.astype(float).transpose(2,0,1)
 count=int(((norm(xyz-o.robot_state.end_effector_poses['primary'].position)<1.7*r)&(z>0)&(red>green+12)&(red>blue+2)).sum())
 log('visual_hold',pixels=count)
 if count<8:return 'hold unconfirmed'
 if not move('carry',np.r_[dest[:2],height],1,True):return 'carry'
 if not move('lower',dest+[0,0,r+.028],1,True):return 'lower'
 hold('release',-1,18)
 return 'goal absent'
