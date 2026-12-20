import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
class Finish(Exception):pass
def norm(x):return np.linalg.norm(x,axis=-1)
def fit(x):
 p=x[:,:2];a=np.linalg.lstsq(np.c_[2*p,np.ones(len(p))],(p*p).sum(1),rcond=None)[0]
 c=a[:2];return c,np.median(norm(p-c))
def draw(video,pts,path,target,t,label):
 if video is None:return
 im=Image.new('RGB',(320,320));d=ImageDraw.Draw(im)
 def xy(p):return (int(160-260*p[1]),int(282-260*p[0]))
 for p in pts:d.point(xy(p),fill=(80,150,200))
 d.line([xy(x) for x in path],fill='orange' if label=='candidate' else 'lime',width=2)
 u,v=xy(target);d.ellipse((u-4,v-4,u+4,v+4),outline='yellow')
 d.text((3,3),'cached t=%d physical cloud / %s'%(t,label))
 for _ in range(10):video.stdin.write(im.tobytes())
def solve(read,step,observe,call,note,video):
 im,d,K,T,t=observe()
 q,p,R,g=read()
 z=call('cu',('depth',d,K,T,q));y,x=np.indices(z.shape)
 cloud=np.stack([(x-160)*z/K[0,0],(y-160)*z/K[1,1],z],-1)@Rot.from_quat(np.roll(T[3:],-1)).as_matrix().T+T[:3]
 valid=(z>0)&(norm(cloud)<1.15)
 bright=np.uint8(255*(im.astype(float)/255)**.62)
 det=call('dino',bright);masks=call('sam',bright)
 note('masks',[(l,round(s,3),np.argwhere(m).mean(0)) for l,s,m in masks if m.any()])
 note('boxes',det[:8])
 # Locate the dominant horizontal support and shallow circular components.
 from scipy.ndimage import label as components,binary_closing
 zz=cloud[:,:,2];hist,bins=np.histogram(zz[valid],bins=np.arange(-.25,.61,.002))
 table=bins[hist.argmax()]+.001
 labels,count=components(binary_closing(valid&(zz>table+.003)&(zz<table+.11),iterations=1))
 def find(label):
  options=[]
  for l,s,m in masks:
   if label in l and (valid&m).sum()>40:options.append((s,m))
  for l,s,(a,b,c,h) in det:
   if label not in l:continue
   m=(x>=a)&(x<c)&(y>=b)&(y<h)
   if (m&valid).sum()<40:continue
   options.append((s*.75,m))
   for ml,conf,ms in masks:
    if label not in ml:continue
    if (m&ms).sum()/max(1,(m|ms).sum())>.5:options.append((s+conf*.25,ms))
  if label=='plate':
   for i in range(1,count+1):
    mask=(labels==i)&valid&(zz>table+.003)
    if mask.sum()<150:continue
    pt=cloud[mask]
    zlo,zhi=np.percentile(pt[:,2],[10,95])
    if zhi-zlo>.025:continue
    center=np.median(pt[:,:2],axis=0);rr=norm(pt[:,:2]-center)
    if np.percentile(rr,95)<.022:continue
    circular=np.linalg.eigvalsh(np.cov(pt[:,:2].T))
    score=circular[0]/circular[1]
    if score>.50 and np.median(pt[rr>np.percentile(rr,80),2])>np.median(pt[rr<np.percentile(rr,40),2])+.002:
     options.append((.5+score*.45,mask))
  if label=='bowl':
   for l,s,(a,b,c,h) in det:
    if l!='plate':continue
    m=(x>=a)&(x<c)&(y>=b)&(y<h)&valid
    if m.sum()<100:continue
    heights=cloud[m,2]
    if not options and np.ptp(np.percentile(heights,[10,90]))>.028 and np.median(heights)>floor+.024:options.append((s*.5,m))
  if not options:raise Finish('missing '+label)
  def rank(option):
   score,m=option
   Y,X=np.where(m)
   if not len(X):return -5
   zsample=zz[m&valid]
   if len(zsample)<40:return -5
   lo,hi=np.percentile(zsample,[10,95])
   if label=='plate':
    score-=min(1.5,max(0,hi-lo-.017)*45)+min(1,max(0,lo-table-.012)*10)
   if label=='bowl':
    score-=min(1,max(0,lo-table-.07)*7)
    if hi-lo<.019:score-=.7
    score-=.55*int(X.min()==0 or X.max()==319 or Y.min()==0)
    supporting=[s for l,s,ms in masks if l in ('burner','stove') and (ms&m).sum()>.12*m.sum() and ms.sum()<m.sum()*6]
    score+=max(supporting,default=0)*.12
    if m[mp].sum()>.25*m.sum():score-=.9
   return score
  m=max(options,key=rank)[1]&valid
  note('rank',label,table,sorted([round(rank(v),2) for v in options],reverse=True)[:6])
  a=cloud[m];top=np.percentile(a[:,2],95)
  band=a[a[:,2]>top-.014]
  if label=='bowl':band=a[np.abs(a[:,2]-top)<.004]
  c,r=fit(band)
  if label=='bowl':
   for _ in range(3):
    residual=np.abs(norm(band[:,:2]-c)-r)
    core=band[residual<=np.percentile(residual,82)]
    if len(core)>12:c,r=fit(core)
  note(label,len(a),c,r,top,np.percentile(a[:,2],[5,50]))
  return c,r,top,m
 plate,rp,floor,mp=find('plate');bowl,r,top,mb=find('bowl')
 if not .015<r<.14 or not .02<rp<.2:raise Finish('fit')
 scene=cloud[valid];scene=scene[(scene[:,2]>-.17)&(scene[:,0]>.05)]
 support=np.percentile(cloud[mb,2],4)-.004
 moving=(norm(scene[:,:2]-bowl)<r+.007)&(scene[:,2]>support)&(scene[:,2]<top+.01)
 held=scene[moving];world=scene[~moving]
 if len(held)<20:raise Finish('sparse')
 a,b,_=call('cu',('fk',q[None]))
 off=b[0].T@(p-a[0]);note('tcp',off)
 def move(target,D,stage,grip,pts,carry=False):
  q,p,R,g=read()
  note('plan',stage,target)
  res=call('cu',('plan',q,target-D@off,D,pts))
  if isinstance(res,str):note('reject',res);raise Finish('no route '+stage)
  hand,rot,spheres=res;route=hand+rot@off
  draw(video,pts,route,target,t,'candidate')
  if carry:
   tree=cKDTree(pts);local=(held-grasp)@D
   for j in range(0,len(route),3):
    obj=local@rot[j].T+route[j]
    clear=tree.query(obj[::4])[0]
    if stage=='lift' and route[j,2]<grasp[2]+.025:clear=clear[obj[::4,2]>held[:,2].min()+.012]
    if len(clear) and clear.min()<.004:
     note('payload clearance',j,route[j],clear.min(),held.min(0),held.max(0))
     raise Finish('payload conflict')
  draw(video,pts,route,target,t,'accepted')
  note('accepted',stage,len(route),route[::max(1,len(route)//8)])
  for j in list(range(2,len(route),3))+[len(route)-1]:
   last=j==len(route)-1
   for _ in range(32 if last else 12):
    _,cur,A,_=read()
    dp=(target if last else route[j])-cur
    dr=Rot.from_matrix((D if last else rot[j])@A.T).as_rotvec()
    if norm(dp)<(.003 if last else .010) and norm(dr)<(.04 if last else .09):break
    if norm(dp)>.11:raise Finish('lost tracking')
    step(np.r_[np.clip(dp*.48,-.012,.012),np.clip(dr*.45,-.055,.055),grip],stage)
  if norm(read()[1]-target)>.015:raise Finish('tracking '+stage)
 obstacles=world[(world[:,2]>top-.008)&(world[:,2]<top+.32)]
 def clearance(ang):
  u=np.array([np.cos(ang),np.sin(ang)])
  return min(.22,norm(obstacles[:,:2]-(bowl+u*r)).min(initial=.3))-.018*abs(u[0])-.01*u[0]
 theta=max(np.arange(0,2*np.pi,np.pi/12),key=clearance)
 u=np.array([np.cos(theta),np.sin(theta)])
 axis=u if u[1]>=0 else -u
 D=np.array([[axis[1],-axis[0],0],[-axis[0],-axis[1],0],[0,0,-1]])
 grasp=np.r_[bowl+r*u,top-.016]
 hi=max(top,floor)+.135
 above=grasp.copy();above[2]=hi
 move(above,D,'approach',-1,scene)
 move(grasp,D,'descend',-1,world)
 for _ in range(24):step(np.r_[np.zeros(6),1],'close')
 observe(1);note('closed',read()[3])
 move(above,D,'lift',1,world,True)
 observe(1)

 _,d1,k1,T1,_=observe()
 z1=call('cu',('depth',d1,k1,T1,read()[0]))
 cloud1=np.stack([(x-160)*z1/k1[0,0],(y-160)*z1/k1[1,1],z1],-1)@Rot.from_quat(np.roll(T1[3:],-1)).as_matrix().T+T1[:3]
 test=cloud1[z1>0];pred=held+read()[1]-grasp
 ratio=float(np.mean(cKDTree(test).query(pred)[0]<.012))
 note('lift RGBD match',ratio)
 if ratio<.15:raise Finish('empty')
 end=np.r_[plate+r*u,hi]
 try:move(end,D,'carry',1,world,True)
 except Finish as failure:
  if str(failure) not in ('payload conflict','no route carry'):raise
  direction=end[:2]-above[:2];direction/=norm(direction)
  normal=np.array([-direction[1],direction[0]])
  nearby=world[(world[:,2]>hi-(top-support)-.03)&(world[:,2]<hi+.14)]
  def score(mid):
   way=np.concatenate([np.linspace(above,mid,12),np.linspace(mid,end,12)])
   clear=cKDTree(nearby[:,:2]).query(way[:, :2]-r*u)[0]
   return np.minimum(.16,clear).sum()-.2*norm(mid)
  variants=[(above+end)*.5+np.r_[normal*b,0.] for b in [-.12,.12,-.19,.19]]
  for mid in sorted(variants,key=score,reverse=True):
   try:move(mid,D,'detour',1,world,True);break
   except Finish as issue:
    if str(issue) not in ('payload conflict','no route detour'):raise
  else:raise Finish('no detour')
  move(end,D,'carry',1,world,True)
 final=end.copy();final[2]=floor+grasp[2]-held[:,2].min()+.018
 move(final,D,'lower',1,world,True)
 for _ in range(35):step(np.r_[np.zeros(6),-1],'release')
 raise Finish('incomplete')
