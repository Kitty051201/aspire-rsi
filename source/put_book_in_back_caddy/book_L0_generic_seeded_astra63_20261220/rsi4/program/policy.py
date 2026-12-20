import numpy as np,cv2
from scipy.spatial import cKDTree

def components(p,valid,table):
 fg=(valid&(p[:,:,2]>table+.006)).astype('uint8')
 n,labels,stats,centers=cv2.connectedComponentsWithStats(fg,8)
 for i,(x,y,w,h,k) in enumerate(stats):
  if not i or k<75:continue
  pts=p[labels==i]
  c,u,L,W=rect(pts);H=np.percentile(pts[:,2],99.7)-table
  if W<.005 or W>.08 or L<1.5*W or L<.28*H or H<1.5*W or np.percentile(pts[:,2],3)>table+.35*H:continue
  yield [int(x),int(y),int(x+w),int(y+h)],pts

class Failed(Exception):pass
def iou(a,b):
 w=np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]);v=np.maximum(w,0).prod()
 return v/(np.prod(np.subtract(a[2:],a[:2]))+np.prod(np.subtract(b[2:],b[:2]))-v+1)
def rect(p):
 (cx,cy),(w,h),a=cv2.minAreaRect(p[:,:2].astype('f'))
 a=np.radians(a+90*(h>w));u=np.array([np.cos(a),np.sin(a)])
 if u[0]<0:u=-u
 return np.array([cx,cy]),u,max(w,h),min(w,h)
def solve(x,step,note,svc,draw):
 def cu(name,*a):return svc('cu',name,*a)
 p,mask=cu('depth',x)
 rgb=x['rgb0']
 sam=svc('sam','predict',rgb);dino=svc('dino','predict',rgb)
 valid=(p[:,:,0]>.085)&(p[:,:,0]<1.)&(np.abs(p[:,:,1])<.72)
 q=p[valid];z=np.rint(q[:,2]*500).astype(int);z=z[(z>-100)&(z<75)]
 table=(np.argmax(np.bincount(z+100))-100)/500
 def detect(book):
  cand=[]
  for l,s,b,m in sam:
   if (l=='book')!=book:continue
   t=max([v*iou(b,c) for ll,v,c,_ in dino if (ll=='book')==book]+[0])
   pts=p[valid&m&(p[:,:,2]>table+.009)]
   if len(pts)<65:continue
   c,u,L,W=rect(pts)
   if book and (W>.082 or W<.005 or L<1.5*W):continue
   if not book and L<.14:continue
   cand.append((s+t,pts,b,l))
  if book and max([a[0] for a in cand]+[0])<.30:
   note('uncertain full view',dict(score=max([a[0] for a in cand]+[0])))
   cand=[]
   for b,pts in components(p,valid,table):
    x0,y0,x1,y1=b
    side=min(len(rgb),round(1.6*max(x1-x0,y1-y0)))
    col,row=np.clip([(x0+x1-side)//2,(y0+y1-side)//2],0,len(rgb)-side)
    crop=np.ascontiguousarray(rgb[row:row+side,col:col+side])
    bb=np.array(b)-[col,row,col,row]
    scores=[]
    for engine in ('sam','dino'):
     pred=svc(engine,'predict',crop)
     scores.append(max([v*iou(bb,c) for l,v,c,_ in pred if l=='book']+[0]))
    note('crop check',dict(box=b,side=side,scores=scores))
    if max(scores)>.16:cand.append((sum(scores),pts,b,'book'))
  if not cand:raise Failed('missing '+('book' if book else 'caddy'))
  v,a,b,l=max(cand,key=lambda z:z[0]);note(l,dict(score=v,box=b,n=len(a)))
  return a
 book=detect(True);box=detect(False)
 bc,u,L,W=rect(book);top=np.percentile(book[:,2],99.7);H=top-table
 R=np.array([[u[0],u[1],0],[u[1],-u[0],0],[0,0,-1.]])
 def inbook(a):return (np.abs((a[:,:2]-bc)@R[:2,:2])<np.array([L,W])*.5+.01).all(1)&(a[:,2]<top+.014)
 cloud=q[(q[:,2]>table+.005)&~inbook(q)]
 # visible rear rim of organizer
 low,high=np.percentile(box[:,:2],[4,96],axis=0)
 rim=np.percentile(box[:,2],98)
 note('geometry',dict(table=table,bc=bc,L=L,W=W,H=H,R=R,low=low,high=high,rim=rim,n=len(cloud)))
 cached=(0,len(cloud),0)
 def move(stage,target,A,close=False,carry=False,speed=.045):
  nonlocal x
  qpath,f,err=cu('plan',x['q'],target,A,cloud)
  if err:note('rejected',dict(stage=stage,target=target,error=err));return False
  pos,rots,spheres=f
  draw(cloud,pos,target,False,cached)
  clearance=None
  if carry:
   sizes=np.array([L,W,H])
   grid=np.stack(np.meshgrid(*[np.linspace(-d/2,d/2,int(d/.01)+2) for d in sizes]),-1).reshape(-1,3)
   grid[:,2]+=.093+H/2-pinch
   sample=(grid@rots.transpose(0,2,1)+pos[:,None]).reshape(-1,3)
   clearance=cKDTree(cloud).query(sample)[0].min()
   if clearance<(.002 if stage=='lower' else .008):
    note('payload conflict',dict(stage=stage,clearance=clearance,target=target));return False
  draw(cloud,pos,target,True,cached)
  note('route',dict(stage=stage,target=target,waypoints=len(pos),clearance=clearance))
  j=0
  for count in range(210):
   while j+1<len(qpath) and np.max(np.abs(qpath[j+1]-x['q']))<speed*1.65:j+=1
   if j<len(qpath)-1 and np.max(np.abs(qpath[j]-x['q']))<speed:j+=1
   error=qpath[j]-x['q']
   if j==len(qpath)-1 and abs(error).max()<.002:break
   act=error/max(.11,abs(error).max()*.11/(speed*2.1))
   x=step(np.r_[act,1 if close else -1],stage)
  note(stage,dict(tcp=x['tcp'],fingers=x['fingers'],err=x['tcp'][:3,3]-target),True)
  if np.linalg.norm(x['tcp'][:3,3]-target)>.025:raise Failed('tracking '+stage)
  return True
 A=np.diag([1.,-1.,-1.])
 look=np.r_[low[0]-.01,(low[1]+high[1])/2,rim+.36]
 if not move('survey',look,A):raise Failed('survey unreachable')
 w,_=cu('depth',x,'1')
 mid=(low+high)/2
 span=high-low
 rear=w[(w[:,:,0]>low[0]-.015)&(w[:,:,0]<high[0]+.015)&(w[:,:,1]>low[1]-.018)&(w[:,:,1]<high[1]+.018)&(w[:,:,2]>table+.02)&(w[:,:,2]<rim+.03)]
 # Detect the transverse divider between front and back within central bay.
 center=rear[np.abs(rear[:,1]-mid[1])<.10*span[1]]
 divider=center[abs(center[:,0]-mid[0])<.28*span[0]]
 if len(divider)<10:raise Failed('missing divider')
 edge=center[center[:,0]<mid[0]-.3*span[0]]
 if len(edge)<10:raise Failed('missing back rim')
 walls=rear[np.abs(rear[:,0]-(mid[0]-.23*span[0]))<.12*span[0]]
 ys=walls[abs(walls[:,1]-mid[1])<.28*span[1],1]
 dest=np.r_[(np.median(edge[:,0])+np.median(divider[:,0]))/2,(np.percentile(ys,10)+np.percentile(ys,90))/2 if len(ys)>30 else mid[1]]
 note('rear',dict(dest=dest,divider=np.median(divider,0),edge=np.median(edge,0),wall_y=np.percentile(ys,[10,90]) if len(ys) else []))
 cached=(0,len(cloud),x['t']);cloud=np.vstack([cloud,rear])
 pinch=min(H*.20,.026);z=top+.093-pinch
 if not move('approach',np.r_[bc,z+.075],R):raise Failed('approach')
 if not move('pinch',np.r_[bc,z],R,speed=.016):raise Failed('pinch')
 hold=x['q']
 for k in range(16):x=step(np.r_[np.clip((hold-x['q'])/.11,-1,1),1],'close')
 note('closed',x['fingers'],True)
 safe=rim+.093+H-pinch+.055
 if not move('lift',np.r_[bc,safe],R,True,True,.022):raise Failed('lift')
 # Confirm by RGB-D returns within predicted footprint below the pads.
 counts=[]
 for camera in ('0','1'):
  points,_=cu('depth',x,camera)
  local=(points.reshape(-1,3)-x['tcp'][:3,3])@x['tcp'][:3,:3]
  visible=(abs(local[:,0])<L/2+.01)&(abs(local[:,1])<W/2+.01)&(local[:,2]>.123)&(local[:,2]<.093+H)
  counts.append(int(np.sum(visible)))
 note('held RGB-D',dict(external_wrist_points=counts))
 if max(counts)<40:raise Failed('unconfirmed payload')
 # Align long edge with the caddy's rear wall.
 B=np.array([[0.,-1,0],[-1,0,0],[0,0,-1.]])
 if u[1]>0:B[:2,:2]*=-1
 for point,rr in [(np.r_[dest,safe],B),(np.r_[low[0]+.13,bc[1],safe],B)]:
  if move('carry',point,rr,True,True,.025):break
 else:raise Failed('carry')
 if np.linalg.norm(x['tcp'][:2,3]-dest)>.02 and not move('align',np.r_[dest,safe],B,True,True,.025):
  # Approach via the side of the observed tall obstacle envelope facing the destination.
  tall=cloud[(cloud[:,2]>safe-.093-H+pinch-.02)&(cloud[:,0]>dest[0])&(cloud[:,0]<bc[0]+L)&(cloud[:,1]>min(bc[1],dest[1])-L/2)&(cloud[:,1]<max(bc[1],dest[1])+L/2)]
  margin=np.hypot(L,W)/2+.045
  side=np.sign(bc[1]-dest[1])
  last=np.percentile(side*tall[:,1],99) if len(tall) else side*bc[1]-margin
  via_y=side*max(side*bc[1],last+margin)
  via_x=min(dest[0],np.percentile(tall[:,0],1)-margin if len(tall) else dest[0])
  note('detour',dict(nearby_tall=len(tall),via=[via_x,via_y],margin=margin))
  for px,py,h in [(via_x,via_y,safe+.025),(dest[0],bc[1],safe+.07),(dest[0],bc[1],safe)]:
   if not move('bypass',np.array([px,py,h]),B,True,True,.025):continue
   if move('realign',np.r_[dest,safe],B,True,True,.025):break
  else:raise Failed('no payload-safe detour')
 for height in [.12,.14,.16,.093+H-pinch+.013]:
  if move('lower',np.r_[dest,rim+height],B,True,True,.016):break
 else:raise Failed('lower')
 hold=x['q']
 for k in range(30):x=step(np.r_[np.clip((hold-x['q'])/.11,-1,1),-1],'release')
