from per import *
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
norm=np.linalg.norm
class Stop(Exception):pass
def circle(p):
 x=p[:,:2]
 m=(np.percentile(x,98,axis=0)+np.percentile(x,2,axis=0))/2
 fit=least_squares(lambda v:norm(x-v[:2],axis=1)-v[2],np.r_[m,np.median(norm(x-m,axis=1))],loss='soft_l1',f_scale=.003)
 return fit.x[:2],fit.x[2]
def perception(o):
 p,scene=depth(o)
 ds,ms=detect(o['ext']['rgb'])
 table=np.round(scene[:,2],3)
 h,c=np.unique(table,return_counts=True)
 table=h[c.argmax()]
 rows=[]
 for label,score,m,b in ms:
  pts=p[m];pts=pts[np.isfinite(pts[:,0])]
  if len(pts)<40:continue
  lo,hi=np.percentile(pts,[3,97],axis=0)
  if label=="bottle":
   pts=pts[pts[:,2]>table+.07]
   if len(pts)<40:continue
   lo,hi=np.percentile(pts,[3,97],axis=0)
  if norm(hi-lo)>.34:continue
  conf=max([d['score'] for d in ds if label in d['label'] and norm(np.subtract(b,d['box']))<24]+[0])
  rows.append((label,score+conf,pts,lo,hi))
 def best(name,test):
  valid=[r for r in rows if r[0]==name and test(*r[2:])]
  if not valid:raise Stop('no '+name)
  return max(valid,key=lambda r:r[1])
 _,_,plate,l,u=best('plate',lambda x,l,u:u[2]<table+.045)
 dest=(l+u)/2;dest[2]=u[2]
 stoves=[(score,lo,hi) for name,score,_,lo,hi in rows if name=="stove" and lo[2]<table+.035]
 candidates=[]
 for label,score,pts,lo,hi in rows:
  if label!='bowl':continue
  # Suppress depth leakage through blurry silhouettes around a compact rim.
  med=np.median(pts,axis=0)
  dist=norm(pts-med,axis=1)
  pts=pts[dist<2.3*np.median(dist)]
  l,u=np.percentile(pts,[4,96],axis=0)
  span=max(u[:2]-l[:2])
  dz=u[2]-l[2]
  if dz<.022 or l[2]<=table+.013 or not .13<dz/span<.9:continue
  rim=pts[pts[:,2]>u[2]-.004]
  if len(rim)<12:continue
  center,r=circle(rim)
  if not .55<r*2/span<1.45:continue
  support=max([w for w,a,b in stoves if np.all((center>=a[:2]-r*.5)&(center<=b[:2]+r*.5)) and a[2]<l[2] and b[2]>l[2]-.5*dz]+[0])
  # A tabletop stove is a low burner surface, unlike a cabinet with drawers.
  if not support or (l[2]-table)>max(2.5*dz,2*r):continue
  quality=score+support-.5*(l[2]-table)/span
  candidates.append((quality,pts,l,u))
  print('supported rim',quality,center,r,support)
 if not candidates:raise Stop('no supported rim')
 _,bowl,l,u=max(candidates,key=lambda x:x[0])
 rim=bowl[bowl[:,2]>u[2]-.004]
 if len(rim)<12:raise Stop('rim')
 center,r=circle(rim);top=np.median(rim[:,2])
 if not .55<r*2/max(u[:2]-l[:2])<1.45:raise Stop('circle')
 bottom=np.percentile(bowl[:,2],2)
 human=[]
 for label in ['human hand','bottle']:
  _,_,x,a,b=best(label,lambda x,a,b:a[2]>table+.07)
  human.extend(x)
 human=np.array(human)
 print('objects',table,center,r,top,bottom,dest,human.min(0),human.max(0),flush=True)
 # Map surface plus filtered depth at thin edges
 scene=np.vstack([scene,p[np.isfinite(p[:,:,0])][::3]])
 scene=scene[(scene[:,0]>.09)&(scene[:,0]<1)&(abs(scene[:,1])<.6)&(scene[:,2]>table-.013)]
 scene=np.unique(np.round(scene/.005),axis=0)*.005
 return scene,center,r,top,bottom,dest,human,table
def run(o,step,event):
 scene,c,r,z,b,dest,human,table=perception(o)
 outward=np.array([0,1])
 offset=outward*r*.91
 grasp=np.r_[c+offset,z-.018]
 delta=np.r_[-offset,(z+b)*.5-grasp[2]]
 height=z-b
 low,h=np.percentile(human,[2,98],axis=0)
 human_tree=cKDTree(human)
 # account for occluded backside
 shadow=np.vstack([human-[s,0,0] for s in np.arange(0,.046,.01)])
 guard=cKDTree(shadow)
 obj=(norm(scene[:,:2]-c,axis=1)<r+.009)&(scene[:,2]>b-.008)&(scene[:,2]<z+.01)
 world=scene[~obj]
 print('grasp',grasp,'delta',delta)
 def act(a,phase):
  nonlocal o
  o=step(a,phase)
 def go(goal,phase,g=-1,carried=False,contact=False):
  obs=world if contact or carried else scene
  if contact:
   local=(norm(obs[:,:2]-c,axis=1)<r+.033)&(obs[:,2]<=b+.003)
   obs=obs[~local]
  obs=np.vstack([obs,shadow[::6]])
  req=dict(model='panda',base_frame='panda_link0',joint_positions={'arm':o['q'].tolist()},joint_names={'arm':['panda_joint'+str(i+1) for i in range(7)]},base_transforms={'arm':np.eye(4).tolist()},end_effector_links={'arm':'panda_hand'},arm='arm',scene_points_base64=enc(obs.astype('f')),voxel_size_m=.009,target=dict(type='pose',position=(goal+[0,0,.097]).tolist(),quaternion_wxyz=[0,1,0,0]))
  print(phase,o['t'],goal,flush=True)
  try:res=call('18/plan',req)
  except urllib.error.HTTPError as e:
   if e.code==422:raise Stop('no plan '+phase)
   raise
  path=dec(res['joint_positions_base64'])
  fk=call('18/fk',dict(q=path.tolist()))
  R=Rot.from_quat(np.roll(fk['rot'],-1,axis=1)).as_matrix()
  route=np.array(fk['pos'])+.097*R[:,:,2]
  held=route+R@(delta*[1,-1,-1])
  gap=guard.query(held)[0].min()-np.hypot(r,height/2)
  print('route',len(path),route[-1],route.min(0),route.max(0),'payload gap',gap)
  event(phase,obs,route,goal,False)
  if carried and gap<.014:raise Stop('payload guard '+phase)
  if carried:
   tree=cKDTree(world)
   for pos in held:
    near=world[tree.query_ball_point(pos,r+height+.01)]
    if np.any((norm(near[:,:2]-pos[:2],axis=1)<r+.004)&(abs(near[:,2]-pos[2])<height/2+.003)&(near[:,2]>b+.008)):raise Stop("payload map "+phase)
  event(phase,obs,route,goal,True)
  i=0
  for j in range(170):
   q=o['q']
   while i<len(path)-1 and abs(path[i]-q).max()<.041:i+=1
   err=path[i]-q
   if i==len(path)-1 and abs(err).max()<.002:break
   act(np.r_[np.clip(1.18*err/.05,-1,1),g],phase)
  print('arrive',o['t'],o['tcp'],o['grip'])
  if norm(o['tcp']-goal)>.014:raise Stop('tracking '+phase)
 hover=grasp+[0,0,max(r*2,.085)]
 go(hover,'approach')
 go(grasp,'pinch',contact=True)
 for _ in range(14):act(np.r_[np.zeros(7),1],'close')
 go(hover,'lift',1,True,True)
 def held_check():
  cloud,_=depth(o,'wrist')
  pts=cloud[np.isfinite(cloud[:,:,0])]
  pts=pts[(norm(pts[:,:2]-(o['tcp']+delta)[:2],axis=1)<r+.012)&(abs(pts[:,2]-(o['tcp']+delta)[2])<height*.65)]
  print('held points',len(pts),o['tcp'],o['grip'])
  if len(pts)<80:raise Stop('no payload')
 held_check()
 place=np.r_[dest[:2]+offset,dest[2]+grasp[2]-b+.032]
 via=np.r_[min(hover[0],low[0]-2*r),max(place[1],h[1]+3*r),hover[2]]
 go(via,'bypass',1,True)
 go(np.r_[place[:2],hover[2]],'transfer',1,True)
 held_check()
 go(place,'lower',1,True)
 for _ in range(26):act(np.r_[np.zeros(7),-1],'release')
