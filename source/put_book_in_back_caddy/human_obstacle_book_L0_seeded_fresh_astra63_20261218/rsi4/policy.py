from geometry import cloud
from vision import rpc,segment
import numpy as np,cv2
from scipy.spatial.transform import Rotation
class Stop(Exception):pass
def bounds(x,p=1):return np.percentile(x,[p,100-p],axis=0)
def infer(o,report):
 im,z,T,f=o['agentview']
 v=rpc('depth',q=o['q'],z=z,T=T,f=f)
 z=v['depth'];p=cloud(z,T,f);valid=z>0
 table=np.unique(np.round(p[valid][:,2],3),return_counts=True)
 floor=table[0][table[1].argmax()]
 ok=valid&(p[:,:,0]>.12)&(p[:,:,0]<.9)&(abs(p[:,:,1])<.5)&(p[:,:,2]>floor+.004)&(p[:,:,2]<.6)
 boxes,masks=segment(im)
 def find(name):
  ranked=[]
  for m,s in masks[name]:
   if (m&ok).sum()<55:continue
   score=s*(m&ok).sum()/m.sum()
   for (l,t,r,b),conf,label in boxes:
    if name in label:
     box=np.zeros_like(m);box[max(0,int(t)):int(b),max(0,int(l)):int(r)]=1
     score+=conf*(box&m).sum()/m.sum()
   ranked.append((score,m&ok))
  if not ranked or max(a for a,_ in ranked)<.28:
   for (l,t,r,b),conf,label in boxes:
    if name not in label:continue
    m=np.zeros_like(ok);m[max(0,int(t)):int(b),max(0,int(l)):int(r)]=1
    cnt,cc,stats,_=cv2.connectedComponentsWithStats((m&ok).astype('uint8'))
    for k in range(1,cnt):
     if stats[k,-1]>80:ranked.append((conf*stats[k,-1]/m.sum(),cc==k))
  if not ranked:raise Stop('missing '+name)
  mask=max(ranked,key=lambda r:r[0])[1]
  n,cc,stats,_=cv2.connectedComponentsWithStats(cv2.dilate(mask.astype('uint8'),np.ones((3,3),'uint8')))
  return mask&(cc==1+np.argmax(stats[1:,-1]))
 try:cm=find('desk organizer')
 except Stop:
  # Identify an elongated multi-wall footprint in the accepted cloud.
  cells=np.rint(p[ok,:2]/.009).astype(int)
  cells-=cells.min(0)
  grid=np.zeros(cells.max(0)+1,'uint8');grid[tuple(cells.T)]=1
  _,parts=cv2.connectedComponents(cv2.dilate(grid,np.ones((3,3),'uint8')))
  labels=parts[tuple(cells.T)];items=[]
  for j in np.unique(labels):
   mask=np.zeros_like(ok);mask[ok]=labels==j
   if mask.sum()<150:continue
   lo,hi=bounds(p[mask]);w,l,height=hi-lo
   if l<1.4*w or lo[2]-floor>.05:continue
   if any((mask&m).sum()>.35*m.sum() for k in ['bottle','hand'] for m,s in masks[k] if s>.2):continue
   hist=np.histogram(p[mask,0],bins=12,range=(lo[0],hi[0]))[0]
   if min(hist[:3].max(),hist[4:8].max(),hist[-3:].max())<.012*mask.sum():continue
   items.append((l*w,mask))
  if not items:raise Stop('missing supported multi-wall footprint')
  cm=max(items,key=lambda a:a[0])[1]
  report('organizer_depth_recovery',count=len(items))
 count,cc,stats,_=cv2.connectedComponentsWithStats(cv2.dilate(ok.astype('uint8'),np.ones((3,3),'uint8')))
 candidates=[]
 for j in range(1,count):
  m=(cc==j)&ok
  if m.sum()<80:continue
  x=p[m];long,short=sorted(cv2.minAreaRect(x[:,:2].astype('f'))[1],reverse=True)
  bottom,peak=np.percentile(x[:,2],[2,98])
  if not (.004<short<.065 and long>1.65*short and bottom<floor+.035 and peak-bottom>1.8*short):continue
  sam=max([s*(m&mask).sum()/m.sum() for mask,s in masks['book']]+[0])
  dino=0
  for (l,t,r,b),conf,label in boxes:
   if 'book' in label:dino=max(dino,conf*m[max(0,int(t)):int(b),max(0,int(l)):int(r)].sum()/m.sum())
  candidates.append((sam+dino+min(6,long/short)*.05,m))
 if not candidates:
  # Recover disconnected faces only under semantic support. Require a
  # table-supported tall narrow aggregate with no protected-object overlap.
  proposals=list(masks['book'])
  for (l,t,r,b),conf,label in boxes:
   if 'book' in label:
    m=np.zeros_like(ok);m[max(0,int(t)):int(b),max(0,int(l)):int(r)]=1
    proposals.append((m,conf))
  for mask,conf in proposals:
   m=mask&ok
   if m.sum()<80:continue
   x=p[m];long,short=sorted(cv2.minAreaRect(x[:,:2].astype('f'))[1],reverse=True)
   bottom,peak=np.percentile(x[:,2],[2,98])
   if not (.004<short<.065 and long>1.65*short and bottom<floor+.035 and peak-bottom>1.8*short):continue
   if any((m&w).sum()>.3*m.sum() and prob>.5 for key in ['hand','bottle'] for w,prob in masks[key]):continue
   candidates.append((conf,m))
  report('semantic_recovery',count=len(candidates))
 if not candidates:raise Stop('no thin upright book')
 bm=max(candidates,key=lambda x:x[0])[1]
 # Remove pixels on closer objects in front of the organizer via depth connectivity
 levels=np.round(p[:,:,0]/.015).astype(int)
 bins=np.bincount(levels[cm])
 middle_bin=np.argmax(bins)
 good=bins>max(8,bins.max()*.006)
 lower=upper=middle_bin
 while lower>0 and good[lower-1]:lower-=1
 while upper+1<len(bins) and good[upper+1]:upper+=1
 refined=cm&(levels>=lower)&(levels<=upper)
 if refined.sum()>.7*cm.sum():cm=refined
 B=p[bm];C=p[cm]
 lo,hi=bounds(B);top=hi[2]
 rect=cv2.minAreaRect(B[:,:2].astype('f'))
 center=np.array(rect[0]);axis=np.deg2rad(rect[2]+(90 if rect[1][1]>rect[1][0] else 0))
 axis=(axis+np.pi/2)%np.pi-np.pi/2
 L,W=sorted(rect[1],reverse=True)
 if not .003<W<.065 or L<1.3*W:raise Stop('book geometry')
 a,b=bounds(C);h=b[2]
 # rear slot between rear rim and central divider, aligned with long caddy axis
 middle=C[abs(C[:,1]-(a[1]+b[1])/2)<.12*(b[1]-a[1])]
 divider=middle[(middle[:,0]>a[0]+.32*(b[0]-a[0]))&(middle[:,0]<a[0]+.68*(b[0]-a[0]))]
 if not len(divider):raise Stop('missing divider')
 back=np.array([(a[0]+np.median(divider[:,0]))/2,(a[1]+b[1])/2])
 book=np.r_[center,top-.021]
 report('geometry',book=book,axis=axis,L=L,W=W,back=back,rim=h,table=floor,robot=v['robot'].sum(),kept=valid.sum())
 pts=p[ok&~bm]
 pts=pts[(np.linalg.norm(pts[:,:2]-center,axis=1)>L*.64)|(pts[:,2]>top+.01)]
 # include support away from grasp footprint
 surface=p[valid&(abs(p[:,:,2]-floor)<.003)&(p[:,:,0]>.14)&(p[:,:,0]<.9)&(abs(p[:,:,1])<.49)][::4]
 surface=surface[np.linalg.norm(surface[:,:2]-center,axis=1)>L*.8]
 pts=np.concatenate([pts,surface])
 reach=book[2]-floor
 spheres=[[i*L/4,0,.097+reach*j/4,np.linalg.norm([L/4,W/2,reach/4])+.004] for i in (-1,1) for j in (1,3)]
 return book,axis,back,h,reach,np.asarray(spheres),pts
def run(o,step,report,snap,plot):
 book,yaw,back,rim,reach,held,pts=infer(o,report)
 grip=-1
 def tick(q):
  nonlocal o
  o=step(np.r_[np.clip((q-o['q'])/.05,-1,1),grip])
 def move(name,target,angle,carry=False,mappts=None):
  scene=pts if mappts is None else mappts
  quat=np.roll(Rotation.from_euler('zx',[ -angle,np.pi]).as_quat(),1)
  pose=np.r_[target+[0,0,.097],quat]
  report('candidate',name=name,target=target,yaw=angle,carry=carry,t=o['t'])
  v=rpc('plan',q=o['q'],pose=pose,points=scene,held=held if carry else [])
  plot(scene,target,v.get('tcp'),o['t'],name)
  if 'reason' in v:
   report('rejected',reason=str(v['reason'])[:1100]);raise Stop(name+' planner')
  route=v['route'];report('accepted',length=len(route),from_tcp=v['tcp'][0],to_tcp=v['tcp'][-1])
  i=0
  while i<len(route)-1:
   while i<len(route)-1 and max(abs(route[i]-o['q']))<(.032 if carry else .043):i+=1
   tick(route[i])
  for j in range(16):
   tick(route[-1])
   if max(abs(route[-1]-o['q']))<.0015:break
  report('arrive',t=o['t'],tcp=o['tcp'],gap=o['g']);snap(o,name)
 def wait(n):
  q=o['q']
  for _ in range(n):tick(q)
 move('approach',book+[0,0,.082],yaw)
 move('grasp',book,yaw)
 grip=1;wait(16);snap(o,'close')
 report('close',gap=o['g'],tcp=o['tcp'])
 lift=max(rim+reach+.048,book[2]+.12)
 move('lift',np.r_[book[:2],lift],yaw,True)
 # RGB-D confirmation of newly raised geometry
 im,z,T,f=o['agentview'];z=rpc('depth',q=o['q'],z=z,T=T,f=f)['depth'];x=cloud(z,T,f)[z>0]
 rel=x-o['tcp'];count=((np.linalg.norm(rel[:,:2],axis=1)<.058)&(rel[:,2]<-.04)&(rel[:,2]>-reach-.02)).sum()
 report('hold',points=count)
 if count<12:raise Stop('lift unconfirmed')
 placeyaw=np.sign(yaw or 1)*np.pi/2
 move('carry',np.r_[back,lift],placeyaw,True)
 # permit receptacle entry
 allowed=(np.linalg.norm(pts[:,:2]-back,axis=1)<reach)&(pts[:,2]<=rim+.006)
 move('lower',np.r_[back,rim+.047],placeyaw,True,pts[~allowed])
 grip=-1;wait(30)
 raise Stop('released')
