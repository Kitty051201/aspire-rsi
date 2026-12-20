from perception import *
def fk(q):
 p=np.zeros(3);M=np.eye(3)
 for t,x,z in zip([[0,0,.333],[0,0,0],[0,-.316,0],[.0825,0,0],[-.0825,.384,0],[0,0,0],[.088,0,0]],[0,-1,1,1,-1,1,1],q):
  p+=M@t;M=M@R.from_rotvec([np.pi*x/2,0,0]).as_matrix()@R.from_rotvec([0,0,z]).as_matrix()
 return p+M[:,2]*(.1065+.0934)
def infer(a):
 r=cu('map',**a);d,m=semantic(a['rgb'])
 x=xyz(a,r);scene=r['scene']
 levels=np.round(x[:,:,2][r['z']>0],3);u,c=np.unique(levels,return_counts=True);table=u[c.argmax()]
 v,u=np.indices(r['z'].shape);boxes=[b for b,l in zip(d['boxes'],d['text_labels']) if 'fork' in l]
 if boxes:
  l,t,h,b=boxes[0];roi=(u>l-3)&(u<h+3)&(v>t-3)&(v<b+3)
  m=[a for a in m if (a&roi).sum()>.65*a.sum()]+[roi]
 if not m:return
 mask=m[0]&(r['z']>0)&(x[:,:,2]>table+.0015)
 if mask.sum()<16:return
 cloud=x[mask];col=a['rgb'][mask].astype(float)
 axis=np.linalg.eigh(np.cov(cloud[:,:2].T))[1][:,-1]
 s=cloud[:,:2]@axis;lo,hi=np.percentile(s,[2,98]);s=(s-lo)/(hi-lo)
 # The broad, solid handle contrasts with the reflective teeth.
 score=col[:,0]-col[:,2]-.18*col.mean(1)
 if np.median(score[s<.36])<np.median(score[s>.64]):s=1-s
 if axis[0]<0:axis=-axis
 centers=[]
 for frac in [.18,.48,.79,.92]:
  section=cloud[np.abs(s-frac)<.065]
  if len(section)<4:continue
  center=np.median(section,0);center[2]=table+max(.008,np.percentile(section[:,2]-table,80)*.5)
  centers.append(center)
 if not centers:return
 angle=np.arctan2(axis[1],axis[0]);rot=np.array([0,np.cos(angle/2),np.sin(angle/2),0])
 # Keep table outside the finger approach, base mounting and observed arm.
 scene=scene[(scene[:,2]>table-.025)&(np.linalg.norm(scene[:,:2],axis=1)>.16)]
 opening=(np.min([np.linalg.norm(scene[:,:2]-pt[:2],axis=1) for pt in centers],axis=0)<.072)&(scene[:,2]<cloud[:,2].max()+.012)
 obs=scene[~opening]
 return dict(centers=centers,rot=rot,points=obs,cloud=cloud,table=table,filter_stats=r['stats'],dino=d,removed=scene[opening])
def run(a,step,log):
 loc=infer(a)
 if loc is None:return 'fork_not_detected'
 log('perception',**loc)
 for k,p in enumerate(loc['centers']):
  near=loc['points'][np.linalg.norm(loc['points'][:,:2]-p[:2],axis=1)<.23]
  height=max(p[2]+.06,near[:,2].max(initial=p[2])+.045) if k==0 else p[2]+.04
  print('grasp',p,'table',loc['table'],'height',height,flush=True)
  stages=[('above',height),('grasp',p[2])]
  if k:
   for _ in range(14):a=step(np.r_[np.zeros(7),-1],'open')
   stages.insert(0,('lift',height))
  for tag,z in stages:
   target=np.r_[a['pads'].mean(0)[:2] if tag=='lift' else p[:2],z];goal=target+[0,0,.0929]
   log('candidate',goal=target)
   plan=cu('plan',q=a['q'],points=loc['points'],goal=goal,rot=loc['rot'])
   if 'error' in plan:
    log('rejected',reason=str(plan['error']));print(str(plan['error'])[:400]);return 'no_plan'
   path=plan['route'];log('accepted',goal=target,route=np.asarray([fk(q) for q in path]),joints=path,dt=plan['dt'])
   print(tag,len(path),path[-1],fk(path[-1]),flush=True)
   # track joint trajectory spatially with bounded lookahead
   idx=0
   for j in range(190):
    q=a['q']
    while idx<len(path)-1 and np.max(abs(path[idx]-q))<.055:idx+=1
    if idx==len(path)-1 and j>17 and np.linalg.norm(a["pads"].mean(0)-target)<.0048:break
    if idx==len(path)-1 and np.max(abs(path[-1]-q))<(.004 if tag=='grasp' else .012):break
    a=step(np.r_[np.clip((path[idx]-q)*32,-1,1),-1],tag)
   print('arrived',j,a['pads'].mean(0),a['q'],flush=True)
   if np.linalg.norm(a['pads'].mean(0)-target)>.025:return 'tracking'
  for j in range(23):a=step(np.r_[np.clip((path[-1]-a['q'])*32,-1,1),1],'close')
 return 'miss'
