import numpy as np,sys
from scipy.spatial.transform import Rotation as Rot
from pathlib import Path
import json
folder=Path(sys.argv[1]+'/series/C1/development/state_'+sys.argv[2])
notes=json.load(open(folder/'policy_report.json'))
a=np.load(folder/'observations.npz')
for key in ['bowl','plate']:
 _,_,n,c,r,h,_=next(x for x in notes if x[1]==key)
 z=a['t0_c0_depth'];T=a['t0_c0_T'];K=a['t0_c0_K'];y,x=np.indices(z.shape)
 pc=np.stack([(x-160)*z/K[0,0],(y-160)*z/K[1,1],z],-1)@Rot.from_quat(np.roll(T[3:],-1)).as_matrix().T+T[:3]
 p=pc.reshape(-1,3)-np.r_[c,h];dist=np.linalg.norm(p[:,:2],axis=1)
 print(key,'mm',np.round(np.r_[c,r,h]*1000))
 for radius in range(0,160,10):
  m=(dist*1000>=radius)&(dist*1000<radius+10)
  if m.sum():print(radius,m.sum(),np.percentile(1000*p[m,2],[5,25,50,75,95]).round().astype(int))
 if key=='bowl':
  for angle in range(0,360,30):
   d=np.deg2rad(angle);u=np.array([np.cos(d),np.sin(d)])
   m=(p[:,2]>-.01)&(p[:,2]<.27)&(dist>r+.01)
   print(angle,'nearest',round(1000*np.min(np.linalg.norm(p[m,:2]-u*r,axis=1))))
