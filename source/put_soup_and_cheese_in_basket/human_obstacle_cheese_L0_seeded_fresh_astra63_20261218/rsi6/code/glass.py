import numpy as np
from numba import njit
from skimage.filters import gaussian
@njit
def loop(x,offset,r,n):
 for i in range(n):
  for h in range(x.shape[0]-r,r,-1):
   for w in range(x.shape[1]-r,r,-1):
    dx,dy=offset[i,x.shape[0]-r-h,x.shape[1]-r-w]
    for k in range(3):
     x[h,w,k]=x[h+dy,w+dx,k]
 return x
def glass_blur(x,severity):
 sigma,r,n={1:(.1,1,1),10:(1.,2,2)}[severity]
 x=np.uint8(gaussian(np.array(x)/255.,sigma=sigma,channel_axis=-1)*255)
 h,w=x.shape[:2]
 a=np.random.randint(-r,r,size=(n,h-2*r,w-2*r,2))
 return np.clip(gaussian(loop(x,a,r,n)/255.,sigma=sigma,channel_axis=-1),0,1)*255
