from refine import fit_can
import scipy.ndimage as ndi
import os,subprocess as sp,json,base64,sys
from pathlib import Path
from PIL import Image
from motion import *
PROMPTS=['blue soup can','blue and white rectangular package','woven basket','juice bottle','white pedestal','can','small box']
def launch(name):
 return sp.Popen([os.environ[name],'-u',str(Path(__file__).with_name('model.py')),name.lower()],stdin=sp.PIPE,stdout=sp.PIPE,text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='1'))
def request(p,path):
 p.stdin.write(json.dumps([path,PROMPTS])+'\n');p.stdin.flush()
def answer(p):
 for line in p.stdout:
  if line.startswith('OUT '):return json.loads(line[4:])
 raise RuntimeError('model service exited '+str(p.wait()))
def overlap(a,b):
 a,b=np.array(a),np.array(b)
 area=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
 return area/max(1,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-area)
def perceive(data,workers,log,t):
 path='rgb_%03d.png'%t
 img=data['rgb0'];Image.fromarray(img).save(path)
 for p in workers:request(p,path)
 clouds=[];stats=[]
 for k in '01':
  cloud,s=filter_cloud(data['depth'+k],data['K'+k],data['T'+k],data['q'])
  clouds.append(cloud);stats.append(s)
 det,segments=[answer(p) for p in workers]
 log('detection',dino=det,sam=[x[:3] for x in segments],depth=stats)
 P=np.concatenate([p.reshape(-1,3) for p in clouds])
 P=P[np.isfinite(P).all(1)&(P[:,0]>.08)&(P[:,0]<1.05)&(abs(P[:,1])<.6)]
 plane=np.round(P[:,2],3);z,count=np.unique(plane,return_counts=True);floor=z[count.argmax()]
 objects=P[(P[:,2]>floor+.006)&(P[:,2]<data['tcp'][2]+.20)]
 proposals=[]
 for label,score,box in det:
  if score<.14:continue
  y,x=np.indices(img.shape[:2]);a,b,c,d=box
  mask=(x>a)&(y>b)&(x<c)&(y<d)
  segments.append((label,score*.8,box,base64.b64encode(mask.tobytes())))
 for label,score,box,raw in segments:
  mask=np.frombuffer(base64.b64decode(raw),np.bool_).reshape(img.shape[:2])
  valid=mask&np.isfinite(clouds[0][:,:,0])&(clouds[0][:,:,2]>floor+.006)
  xyz=clouds[0][valid]
  if len(xyz)<30:continue
  # Split image masks into physically separate surface clusters.
  grid=np.rint(xyz[:,:2]/.006).astype(int)
  grid-=grid.min(0)
  cells=np.zeros(grid.max(0)+1,bool);cells[tuple(grid.T)]=True
  comp,n=ndi.label(ndi.maximum_filter(cells,3),np.ones((3,3)))
  ids=comp[tuple(grid.T)]
  for j in np.unique(ids):
   part=xyz[ids==j]
   if len(part)<35 or len(part)<.14*len(xyz):continue
   lo,hi=np.percentile(part,[2,98],axis=0)
   color=img[valid][ids==j].astype(float)
   chroma=color[:,2]-color[:,0]
   blue=float(np.mean(chroma>5)+.012*np.clip(np.percentile(chroma,85),-25,45))
   conf=max([0]+[b*overlap(box,c) for a,b,c in det])
   proposals.append((score,conf,label,part,blue,hi[2]-floor,lo,hi,box))
 if not proposals:raise ValueError('no segments')
 def rank(key,p):
  s,d,l,xyz,b,h,lo,hi,box=p
  if key=='basket':return s*(l=='woven basket')+d*.24+min(.18,np.ptp(xyz[:,1]))*.8
  if key=='soup':return 1.55*b+.42*s*('can' in l)+.14*d+(h>.04)*1.35-(h>.14)*1.5-.8*abs(np.log(max(.01,(hi[1]-lo[1])/max(h,.001))))
  return 1.35*b+.3*s*('box' in l or 'package' in l)+.14*d+(h<.04)*2.
 result={}
 for key in ['basket','soup','cheese']:
  p=max(proposals,key=lambda p:rank(key,p))
  s,d,l,xyz,b,h,lo,hi,box=p
  if key=='basket':
   mid=(lo+hi)/2
   result[key]=dict(xy=mid[:2],top=hi[2],size=hi-lo,box=box)
   continue
  top=xyz[xyz[:,2]>hi[2]-.005]
  if len(top)<10:raise ValueError('sparse top')
  center=np.median(top[:,:2],axis=0)
  local=objects[(np.linalg.norm(objects[:,:2]-center,axis=1)<.056)&(abs(objects[:,2]-hi[2])<.005)]
  if len(local)>20:top=local
  a,c=np.percentile(top[:,:2],[1,99],axis=0);center=(a+c)/2
  if key=='soup':
   lower=(lo+hi)/2;center[1]=lower[1]
   center[0]=lo[0]+(hi[1]-lo[1])*.49
  size=np.r_[np.maximum(c-a,hi[:2]-lo[:2]),h]
  if key=="soup":center,size=fit_can(objects,floor,center,size);hi[2]=floor+size[2]
  result[key]=dict(xy=center,top=hi[2],size=size,box=box,blue=b)
 log('recognition',floor=floor,accepted=result)
 if np.linalg.norm(result['soup']['xy']-result['cheese']['xy'])<.025:raise ValueError('ambiguous objects')
 # Keep observed surface geometry, with support sampled separately.
 base=P[abs(P[:,2]-floor)<.004][::8]
 return result,floor,np.vstack([objects,base])
