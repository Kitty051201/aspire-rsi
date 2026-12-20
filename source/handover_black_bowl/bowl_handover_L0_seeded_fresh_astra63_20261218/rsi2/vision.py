import numpy as np
from scipy.ndimage import distance_transform_edt,binary_dilation
from scipy.spatial import cKDTree
def cloud(o,tools):
 d=tools('cu','process',{k:o[k] for k in ('q','K','T','depth')})
 y,x=np.indices(d.shape)
 p=np.stack([(x+.5)*d,(y+.5)*d,d],-1)@np.linalg.inv(o['K']).T@o['T'][:3,:3].T+o['T'][:3,3]
 return p,d>0
def scene(o,tools):
 p,valid=cloud(o,tools)
 rgb=o['rgb']
 det=tools('dino','predict',rgb);masks=tools('sam','predict',rgb)
 def pick(name,near=None):
  choices=[]
  for score,m in masks[name]:
   y,x=np.where(m)
   if len(x)<120 or (m&valid).sum()<60:continue
   b=[x.min(),y.min(),x.max(),y.max()]
   def iou(c):
    a=max(0,min(b[2],c[2])-max(b[0],c[0]))*max(0,min(b[3],c[3])-max(b[1],c[1]))
    return a/max(1,(b[2]-b[0])*(b[3]-b[1])+(c[2]-c[0])*(c[3]-c[1])-a)
   confidence=score+max([0]+[r*iou(c) for label,r,c in det if name in label])
   if near is not None:confidence-=4*np.linalg.norm(np.median(p[m&valid],axis=0)-near)
   choices.append((confidence,m))
  if not choices:raise ValueError('missing '+name)
  return max(choices,key=lambda a:a[0])[1]
 # Score foreground components against SAM and GroundingDINO. A box has a flat top,
 # while a bowl has a concave interior. Neither predicate encodes object size.
 import cv2
 vals,cnt=np.unique(np.round(p[valid,2],3),return_counts=True)
 floor=vals[cnt.argmax()]
 raised=valid&(p[:,:,2]>floor+.005)
 labels=cv2.connectedComponents(raised.astype(np.uint8))[1]
 y,x=np.indices(valid.shape)
 def match(name,m):
  n=m.sum()
  def overlap(a):
   k=(m&a).sum()
   return k/max(1,n+a.sum()-k)
  sa=max([0]+[sc*overlap(mask) for sc,mask in masks[name]])
  gd=max([0]+[sc*overlap((x>=l)&(y>=t)&(x<=r)&(y<=b)) for label,sc,(l,t,r,b) in det if name in label])
  return sa+gd
 comps=[]
 for label,n in enumerate(np.bincount(labels.ravel())):
  if not label or n<100:continue
  m=labels==label
  pts=p[m]
  hi=np.percentile(pts[:,2],98)
  flat=(np.abs(pts[:,2]-hi)<.003).mean()
  mid=np.median(pts,axis=0)
  comps.append((m,mid,flat,hi,match('box',m),match('bowl',m),match('hand',m)))
 if not comps:raise ValueError('no elevated components')
 box,near,*_=max(comps,key=lambda t:1.8*t[2]+t[4]-.6*t[5]-t[6])
 choices=[]
 for m,mid,flat,hi,sc,bc,hc in comps:
  if m is box or hi-mid[2]<.006:continue
  choices.append((.65*bc-.5*flat-.5*hc-4*np.linalg.norm(mid-near),m))
 if not choices:raise ValueError('no concave component')
 bowl=max(choices,key=lambda t:t[0])[1]
 if masks['hand']:hand=pick('hand')
 else:hand=max(comps,key=lambda t:t[6])[0]
 b=p[bowl&valid]
 top=np.percentile(b[:,2],98)
 rim=b[b[:,2]>top-.009,:2]
 if len(rim)<20:raise ValueError('sparse rim')
 def circle(a):
  x,y,c=np.linalg.lstsq(np.c_[2*a,np.ones(len(a))],(a*a).sum(1),rcond=None)[0]
  return np.array([x,y]),np.sqrt(x*x+y*y+c)
 center,r=circle(rim)
 for _ in range(3):
  err=np.abs(np.linalg.norm(rim-center,axis=1)-r)
  center,r=circle(rim[err<=np.quantile(err,.86)])
 palm=p[hand&valid]
 palm=palm[palm[:,2]>np.median(palm[:,2])-.025]
 h=p[np.unravel_index(distance_transform_edt(hand&valid).argmax(),valid.shape)].copy()
 h[2]=np.percentile(palm[:,2],98)
 world=p[valid&~binary_dilation(bowl,iterations=2)&(p[:,:,2]>floor-.02)]
 world=world[np.linalg.norm(world,axis=1)<1.16]
 obs=world[world[:,2]>floor+.006]
 print('vision',center,r,top,floor,h,'accepted',len(b),len(palm),len(world),flush=True)
 return dict(center=center,r=r,top=top,floor=floor,h=h,b=b,world=world,obs=obs,palm=palm)
if __name__=='__main__':
 from tools_local import Services
 t=Services()
 try:
  o=dict(np.load('public.npz'));s=scene(o,t);np.savez('scene.npz',**s)
 finally:t.close()
