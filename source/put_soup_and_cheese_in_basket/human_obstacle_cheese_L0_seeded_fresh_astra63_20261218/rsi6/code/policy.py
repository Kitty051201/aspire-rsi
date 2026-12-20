from client import cu,detect
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
def solve(look,step,report,scale,pv):
 cu('reset')
 o=look()
 d,v,stats,hand=cu('map',o)
 u=np.dstack([*np.indices(d.shape)[::-1],np.ones_like(d)])
 x=(u@np.linalg.inv(o['K']).T*d[...,None])@o['T'][:3,:3].T+o['T'][:3,3]
 h=x[:,:,2]
 floor=np.median(h[(d>0)&(abs(h)<.04)])
 good=(d>0)&(h>floor+.006)
 cloud=v[(v[:,2]>floor+.009)&(v[:,2]<.65)&(v[:,0]>.1)&(v[:,0]<1)&(abs(v[:,1])<.5)]
 report('map',stats,len(cloud),floor)
 det,sem=detect(o['rgb'])
 report('detections',[(s,b,l) for s,b,l in det if s>.25])
 def items(labels,word):
  for label in labels:
   for s,m in sem[label]:
    p=x[m&good]
    if len(p)<60:continue
    y0,x0=np.mean(np.argwhere(m),axis=0)
    conf=max([a for a,(l,t,r,b),w in det if word in w and l<x0<r and t<y0<b]+[0])
    lo,hi=np.percentile(p,[1,99],axis=0)
    yield s+.3*conf,p,lo,hi,o['rgb'][m&good].astype(float).mean(0)
 baskets=list(items(['basket'],'basket'))
 if not baskets:return 'basket_missing'
 _,bp,bl,bh,_=max(baskets,key=lambda a:a[0])
 dest=(bl+bh)*.5
 packages=[]
 for s,p,l,h,col in items(['box','can','soup can','cream cheese box'],'box'):
  if h[2]-floor<.05 and max(h[:2]-l[:2])>.035:packages.append((s,p,l,h))
 cans=[]
 for s,p,l,h,col in items(['can','soup can'],'soup'):
  if .045<h[2]-floor<.13 and max(h[:2]-l[:2])<.10:
   cans.append((s+3*(col[2]-col[0])/(col.sum()+1),p,l,h))
 # Thin planar package evidence independent of label recall.
 from scipy.ndimage import label
 cc,n=label(good & (x[:,:,2]>floor+.010)&(x[:,:,2]<floor+.045))
 for k in range(1,n+1):
  p=x[cc==k]
  if len(p)<75:continue
  l,r=np.percentile(p,[2,98],axis=0)
  if r[2]-l[2]<.014 and .025<min((r-l)[:2]) and .048<max((r-l)[:2])<.15:
   packages.append((.42,p,l,r))
 if not packages or not cans:return 'target_missing'
 targets=[]
 for name,values in [('box',packages),('soup',cans)]:
  _,p,l,h=max(values,key=lambda a:a[0])
  top=p[p[:,2]>h[2]-.006]
  if len(top)<15:return 'top_missing'
  lo,hi=np.percentile(top,[1,99],axis=0)
  center=(lo+hi)/2
  center[2]=floor+max(.011,(.58 if name=='box' else .76)*(h[2]-floor))
  targets.append((name,center,l,h))
 report('geometry',targets,bl,bh)
 st=o
 down=np.diag([1.,-1.,-1.])
 grip=-1
 def tick(goal,rot,phase):
  nonlocal st
  dp=goal-st['tcp']
  dr=(R.from_matrix(rot)*R.from_quat(st['quat']).inv()).as_rotvec()
  a=np.r_[dp*min(1,.022/(np.linalg.norm(dp)+1e-9)),np.clip(dr,-.1,.1)]/scale
  st=step(np.r_[np.clip(a,-1,1),float(grip)],phase)
 def draw(route,status,goal):
  if pv is None:return
  im=Image.new('RGB',(384,384))
  g=ImageDraw.Draw(im)
  proj=lambda p:(int(p[0]*330),int(200-p[1]*330))
  g.point([proj(p) for p in cloud],fill='gray')
  g.point([proj(p) for p in world],fill='orange')
  g.line([proj(p) for p in route],fill='lime' if status=='accepted' else 'blue',width=2)
  g.text(proj(goal),'X',fill='white');g.text((5,5),'RGB-D t=0 gray | orange physical map | '+status,fill='white')
  g.text((5,360),'held TCP exclusion radius %.3fm'%rad,fill='white')
  for _ in range(5):pv.put(np.asarray(im))
 def goto(goal,phase):
  goal=np.array(goal)
  orient=pick if phase in ['approach','descend','lift'] else down
  wrist=goal-.097*orient[:,2]
  quat=np.roll(R.from_matrix(orient).as_quat(),1)
  for attempt in range(3):
   res=cu('plan',st['q'],world,wrist,quat)
   if not isinstance(res,str):break
  if isinstance(res,str):report('no_route',phase,goal,res);return False
  pose,spheres=res
  route=pose[:,:3,3]+pose[:,:3,2]*.097
  draw(route,'candidate',goal)
  if grip>0:
   gap=cKDTree(world).query(route+offset)[0].min()
   report('held_clearance',gap,rad)
   if gap<rad+.005:return False
  draw(route,'accepted',goal)
  report('route',phase,len(route),goal)
  for i,point in enumerate(route):
   if np.linalg.norm(point-st['tcp'])>.011:tick(point,pose[i,:3,:3],phase)
  for _ in range(10):
   tick(goal,orient,phase)
   if np.linalg.norm(st['tcp']-goal)<.002:break
  report('arrival',st['tcp'],st['finger'])
  return np.linalg.norm(st['tcp']-goal)<.012
 for index,(name,g,l,h) in enumerate(targets):
  pick=down
  if index:
   # Lean wrist away from the nearest elevated RGB-D obstacle.
   elevated=cloud[(cloud[:,2]>max(h[2],bh[2])+.012)&(np.linalg.norm(cloud[:,:2]-g[:2],axis=1)<.36)]
   if len(elevated):
    diff=np.median(elevated,axis=0)-g
    phi=np.sign(diff[1])*.245
    pick=R.from_euler('x',phi).as_matrix()@R.from_euler('z',-1.2).as_matrix()@down
  world=cloud[~np.all((cloud>l-.012)&(cloud<h+.012),axis=1)]
  offset=(l+h)/2-g
  rad=np.linalg.norm((h-l)/2)
  high=max(bh[2],np.percentile(world[:,2],99.8))+rad+.045
  above=g.copy();above[2]=min(high,.19)
  if not goto(above,'approach') or not goto(g,'descend'):return 'approach_failed'
  grip=1
  for _ in range(15):tick(g,pick,'close')
  report('closed',st['finger'],st['tcp'])
  look(1)
  if not goto(above,'lift'):return 'lift_failed'
  look()
  drop=dest.copy()
  drop[0]-=.12*(bh[0]-bl[0])
  drop[1]+=(index-.5)*(bh[1]-bl[1])*.4
  drop[2]=bh[2]+rad+.021
  mid=np.array([min(g[0],dest[0])-.14,(g[1]+drop[1])/2,high])
  if index:
   mid[0]=min(mid[0],bl[0]-.2)
   if not any(goto([mid[0]+dx,g[1],high-.05],'withdraw') for dx in [0.,-.04,.04]):return 'withdraw_failed'
  if not any(goto(mid+shift,'carry') for shift in ([0.,0.,0.],[-.065,.03,-.025],[-.08,.085,-.04],[.0,.065,.02])):return 'carry_failed'
  if not goto(drop,'place'):
   if not goto(np.array([mid[0],drop[1],high-.03]),'transfer') or not goto(drop,'place'):return 'place_failed' 
  grip=-1
  for _ in range(15):tick(drop,down,'release')
  look()
  if index==0:
   retreat=np.array([mid[0],drop[1],high-.035])
   if not goto(retreat,'retreat') and not goto((retreat+drop)/2,'backoff'):return 'retreat_failed'
   if not any(goto(mid+shift,'return') for shift in ([0.,-.13,-.045],[-.055,-.10,-.055],[.018,-.16,-.04],[0.,-.02,-.072])):return 'return_failed'
 return 'goal_unmet'
