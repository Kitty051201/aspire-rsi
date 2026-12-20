import numpy as np
from numba import njit
from libero.libero.envs.env_wrapper import gaussian,glass_blur
@njit(cache=False)
def shuffle(x,delta,k,n):
 idx=0
 for j in range(n):
  for h in range(x.shape[0]-k,k,-1):
   for w in range(x.shape[1]-k,k,-1):
    dx,dy=delta[idx,0],delta[idx,1];idx+=1
    for c in range(3):x[h,w,c]=x[h+dy,w+dx,c]
 return x
def equivalent(img,level):
 if level not in [1,10]:return glass_blur(img,level)
 sigma,k,n=(.1,1,1) if level==1 else (1.,2,2)
 x=np.uint8(gaussian(np.array(img)/255.,sigma=sigma,channel_axis=-1)*255)
 count=n*(x.shape[0]-2*k)*(x.shape[1]-2*k)
 delta=np.random.randint(-k,k,size=(count,2))
 y=shuffle(x,delta,k,n)
 return np.clip(gaussian(y/255.,sigma=sigma,channel_axis=-1),0,1)*255
if __name__=='__main__':
 x=np.load('probe1clean.npy')
 for k in [1,10]:
  for seed in [0,1]:
   np.random.seed(seed);a=glass_blur(x,k);aa=np.random.random()
   np.random.seed(seed);b=equivalent(x,k);bb=np.random.random()
   print(k,seed,np.array_equal(a,b),aa==bb,np.max(np.abs(a-b)))
   assert np.array_equal(a,b) and aa==bb
