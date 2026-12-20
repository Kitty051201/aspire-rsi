import numpy as np
from rpc import api
from scipy.spatial.transform import Rotation
def decode(q,rgb,depth,K,p,w):
 z,pts,stats=api(12416,q,depth,K,p,w,rgb)
 print('map',stats)
 y,x=np.indices(z.shape); xyz=(np.stack((x+.5,y+.5,np.ones_like(x)),axis=-1)@np.linalg.inv(K).T*z[...,None])@Rotation.from_quat(np.roll(w,-1)).as_matrix().T+p
 boxes=api(12412,rgb,'red apple. green apple. plate. human hand.')
 print('boxes',boxes)
 masks=api(12414,rgb,['red apple','apple','plate','hand'])
 for t,s,m in masks:
  a=xyz[m&(z>0)]
  if len(a): print(t,round(s,2),m.sum(),len(a),np.percentile(a,[2,50,98],axis=0).round(4).tolist(),rgb[m].mean(0).round(1))
 return z,pts,xyz,boxes,masks
if __name__=='__main__':
 d=dict(np.load('../sample.npz'));print(api(12418,d['q']));decode(**d)
