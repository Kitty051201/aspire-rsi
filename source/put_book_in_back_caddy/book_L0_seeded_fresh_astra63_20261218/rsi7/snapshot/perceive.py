from rpc import call
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree
import cv2
prompts=['book','desk organizer','bottle','white box','mug']
def sense(rgb,depth,T,K,q,**kw):
    dep,pts,info=call('cu',op='map',rgb=rgb,depth=depth,T=T,K=K,q=q)
    Y,X=np.indices(dep.shape);xyz=(np.stack((X,Y,np.ones_like(X)),axis=-1)@np.linalg.inv(K).T*dep[...,None])@T[:3,:3].T+T[:3,3]
    logits,boxes,tok=call('dino',rgb=rgb,prompts=prompts)
    masks=call('sam',rgb=rgb,prompts=prompts)
    clouds={}
    for p in prompts:
        conf=logits[:,tok.index(p.split()[0])]
        cx,cy,w,h=boxes[conf.argmax()]*len(rgb)
        roi=(abs(X-cx)<w/2)&(abs(Y-cy)<h/2)
        candidates=[(s+.55*(m&roi).sum()/max(1,(m|roi).sum()),m) for s,m in masks[p]]
        score,mask=max(candidates,key=lambda t:t[0],default=(0,roi))
        clouds[p]=xyz[mask&(dep>0)]
        print(p,round(score,2),round(float(conf.max()),2),len(clouds[p]),np.round(np.percentile(clouds[p],[2,50,98],0),3) if len(clouds[p]) else '')
    clouds['valid_xyz']=xyz[dep>0]
    return clouds,pts,info
if __name__=='__main__':
    data=dict(np.load('sample.npz'))
    print(call('cu',op='fk',q=data['q']))
    clouds,pts,info=sense(**data)
    print(info)
    for p in prompts[:2]:
        a=clouds[p]
        for h in np.arange(a[:,2].max(),a[:,2].min(),-.015)[:15]:
            b=a[(a[:,2]>h-.015)&(a[:,2]<=h)]
            if len(b)>4:print(round(h,3),len(b),np.round(cv2.minAreaRect(b[:,:2].astype('f'))[0],3),np.round(cv2.minAreaRect(b[:,:2].astype('f'))[1],3),round(cv2.minAreaRect(b[:,:2].astype('f'))[2],1))
