from protocol import *
from numba import njit
@njit(cache=False)
def _shuffle(x,r,c,offsets):
 n=0
 for k in range(c):
  for i in range(x.shape[0]-r,r,-1):
   for j in range(x.shape[1]-r,r,-1):
    dx,dy=offsets[n,0],offsets[n,1];n+=1
    # The reference swaps NumPy views. Its second assignment sees the overwritten pixel.
    for a in range(3):x[i,j,a]=x[i+dy,j+dx,a]
 return x
def video_rgb(c,o,t):
 if 'glass' not in c['scene'][-1]:return noisy(c,o,'agentview',t)
 sigma,r,count={1:(.1,1,1),10:(1.,2,2)}[c['scene'][-1]['glass']]
 x=np.uint8(w.gaussian(o['agentview_image'][::-1]/255.,sigma=sigma,channel_axis=-1)*255)
 rng=np.random.RandomState(stream(c['seed'],'agentview',t))
 offsets=rng.randint(-r,r,size=((len(x)-2*r)*(x.shape[1]-2*r)*count,2))
 out=_shuffle(x,r,count,offsets)
 return (np.clip(w.gaussian(out/255.,sigma=sigma,channel_axis=-1),0,1)*255).astype(np.uint8)
if __name__=='__main__':
 for i in [8,9]:
  c=json.load(open('multi4.json'))[i]
  o={'agentview_image':np.random.RandomState(i).randint(0,256,(384,384,3),dtype=np.uint8)}
  for t in [0,73]:
   a=noisy(c,o,'agentview',t);b=video_rgb(c,o,t)
   print('exact',i,t,np.array_equal(a,b),np.sum(a!=b),flush=True)
