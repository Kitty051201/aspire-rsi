import numpy as np,numba
from skimage.filters import gaussian
@numba.njit
def apply(x,d,r,changes):
 k=0
 for i in range(r):
  for y in range(len(x)-d,d,-1):
   for u in range(x.shape[1]-d,d,-1):
    dx,dy=changes[k];k+=1
    for c in range(3):x[y,u,c]=x[y+dy,u+dx,c]
def fast(x,severity):
 sigma,d,r={1:(.1,1,1),10:(1.,2,2)}[severity]
 x=np.uint8(gaussian(np.asarray(x)/255.,sigma=sigma,channel_axis=-1)*255)
 changes=np.random.randint(-d,d,size=((x.shape[0]-2*d)*(x.shape[1]-2*d)*r,2))
 apply(x,d,r,changes)
 return np.clip(gaussian(x/255.,sigma=sigma,channel_axis=-1),0,1)*255
