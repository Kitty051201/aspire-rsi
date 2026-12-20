"""Reproduce installed glass_blur, including view aliasing of tuple assignment."""
import numpy as np
from numba import njit
from skimage.filters import gaussian
@njit
def shuffle(x,r,delta):
 t=0
 for i in range(delta.shape[0]):
  for h in range(x.shape[0]-r,r,-1):
   for w in range(x.shape[1]-r,r,-1):
    dx,dy=delta[i,t,0],delta[i,t,1]
    for c in range(3):x[h,w,c]=x[h+dy,w+dx,c]
    t+=1
  t=0
 return x
def glass_blur(im,severity):
 sigma,r,n={1:(.1,1,1),10:(1.,2,2)}[severity]
 x=np.uint8(gaussian(np.array(im)/255.,sigma=sigma,channel_axis=-1)*255)
 delta=np.random.randint(-r,r,size=(n,(x.shape[0]-2*r)*(x.shape[1]-2*r),2))
 return np.clip(gaussian(shuffle(x,r,delta)/255.,sigma=sigma,channel_axis=-1),0,1)*255
if __name__=='__main__':
 from libero.libero.envs.env_wrapper import glass_blur as original
 from PIL import Image
 im=Image.fromarray(np.load('compat.npz')['rgb0'])
 for severity in (1,10):
  for seed in (17,18):
   np.random.seed(seed);a=original(im,severity);u=np.random.rand()
   np.random.seed(seed);b=glass_blur(im,severity);v=np.random.rand()
   print(severity,seed,np.max(abs(a-b)),u==v)
   assert np.array_equal(a,b) and u==v
