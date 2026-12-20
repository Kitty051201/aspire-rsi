import numpy as np
from scipy.optimize import least_squares
def fit_can(P,floor,center,size):
 width=size[1];height=size[2]
 close=P[(np.linalg.norm(P[:,:2]-center,axis=1)<width*1.22)&(P[:,2]>floor+.23*height)&(P[:,2]<floor+.78*height)]
 if len(close)<45:return center,size
 low,high=np.percentile(close[:,:2],[2,98],axis=0)
 guess=np.r_[low[0]+width/2,(high[1]+low[1])/2,width/2]
 fit=least_squares(lambda a:np.linalg.norm(close[:,:2]-a[:2],axis=1)-a[2],guess,loss='soft_l1',f_scale=.002)
 delta=abs(fit.fun)
 if np.median(delta)>.004 or np.linalg.norm(fit.x[:2]-center)>width*.82 or not width*.33<fit.x[2]<width*.68:return center,size
 center=fit.x[:2]
 inside=P[(np.linalg.norm(P[:,:2]-center,axis=1)<fit.x[2]*1.10)&(P[:,2]<floor+height*1.28)]
 if len(inside)>20:height=np.percentile(inside[:,2],99)-floor
 return center,np.array([2*fit.x[2],2*fit.x[2],height])
