"""Exact acceleration of installed env_wrapper.glass_blur, including ndarray alias semantics."""
import numpy as np
from numba import njit
from skimage.filters import gaussian
@njit
def perturb(x,offset,margin):
    h,w=x.shape[:2]
    for i in range(offset.shape[0]):
        for r in range(h-margin,margin,-1):
            for c in range(w-margin,margin,-1):
                dx,dy=offset[i,h-margin-r,w-margin-c]
                for k in range(x.shape[2]):x[r,c,k]=x[r+dy,c+dx,k]
def apply(im,severity):
    sigma,margin,count={1:(.1,1,1),10:(1.,2,2)}[severity]
    x=np.uint8(gaussian(np.array(im)/255.,sigma=sigma,channel_axis=-1)*255)
    h,w=x.shape[:2]
    offsets=np.random.randint(-margin,margin,size=(count,h-2*margin,w-2*margin,2))
    perturb(x,offsets,margin)
    return np.clip(gaussian(x/255.,sigma=sigma,channel_axis=-1),0,1)*255
