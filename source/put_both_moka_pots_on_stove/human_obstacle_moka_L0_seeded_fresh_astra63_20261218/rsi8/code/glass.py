from numba import njit
import numpy as np
from libero.libero.envs.env_wrapper import gaussian
@njit
def shuffle(x,d,r):
 n=0
 for k in range(r.shape[0]):
  for h in range(x.shape[0]-d,d,-1):
   for w in range(x.shape[1]-d,d,-1):
    u,v=r[k,n%r.shape[1]]
    for c in range(3):x[h,w,c]=x[h+v,w+u,c]
    n+=1
def glass_blur(x,severity):
 sigma,d,n={1:(.1,1,1),10:(1.,2,2)}[severity]
 a=np.uint8(gaussian(np.array(x)/255.,sigma=sigma,channel_axis=-1)*255)
 r=np.random.randint(-d,d,(n,(a.shape[0]-2*d)*(a.shape[1]-2*d),2))
 shuffle(a,d,r)
 return np.clip(gaussian(a/255.,sigma=sigma,channel_axis=-1),0,1)*255
