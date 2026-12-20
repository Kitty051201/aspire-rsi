from rpc import call
import numpy as np,cv2
from scipy.spatial.transform import Rotation as R
def perceive(camera,state,r):
 rgb,d,T,K=camera('agentview')
 det=call('dino',rgb=rgb);sam=call('sam',rgb=rgb,prompt='frying pan')
 a=call('cu',q=state()['q'],depth=d,T=T,K=K)
 xyz=a['xyz'];p=xyz.reshape(-1,3)
 p=p[np.isfinite(p).all(1)&(np.linalg.norm(p,axis=1)<1.05)&(p[:,0]>.06)]
 z,c=np.unique(np.round(p[:,2],3),return_counts=True);table=z[c.argmax()]
 p=p[p[:,2]>table-.025]
 r.update(cloud=p,removed=a['removed'],table=table,detections=det,confidence=sam['scores'],routes=[])
 if not len(sam['masks']):return
 def match(m):
    y,x=np.where(m)
    if not len(y):return 0
    return max([s*np.mean((x>b[0])&(x<b[2])&(y>b[1])&(y<b[3])) for b,s in zip(det['boxes'],det['scores'])]+[0])
 mask=max(zip(sam['scores'],sam['masks']),key=lambda x:x[0]*(.2+match(x[1])))[1]
 r['mask']=mask
 dist=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
 center=np.nanmedian(xyz[dist>.75*dist.max()],axis=0)
 obj=xyz[mask&(xyz[:,:,2]>table+.004)]
 if len(obj)<60:return
 from scipy.spatial import cKDTree
 from scipy.sparse.csgraph import connected_components
 tree=cKDTree(obj)
 count,labels=connected_components(tree.sparse_distance_matrix(tree,.012).tocsr())
 obj=obj[labels==np.bincount(labels).argmax()]
 if len(obj)<60:return
 radius=np.linalg.norm(obj[:,:2]-center[:2],axis=1)
 tail=obj[radius>np.percentile(radius,88)]
 tip=np.median(tail[:,:2],axis=0)
 vec=tip-center[:2];vec/=np.linalg.norm(vec)
 along=(obj[:,:2]-center[:2])@vec
 handle=obj[(along>np.percentile(along,83))&(obj[:,2]<np.percentile(obj[:,2],99.2))]
 if len(handle)<24:return
 axis=np.linalg.eigh(np.cov(handle[:,:2].T))[1][:,-1]
 if axis@vec<0:axis=-axis
 across=np.array([-axis[1],axis[0]])
 u=handle[:,:2]@axis
 target=np.percentile(u,57)
 section=handle[np.abs(u-target)<.014]
 if len(section)<8:return
 left,right=np.percentile(section[:,:2]@across,[5,95])
 xy=axis*target+across*(left+right)/2
 z=np.percentile(section[:,2],93)-np.clip(.32*(right-left),.004,.012)
 r.update(center=center,axis=axis,width=right-left,goal=np.r_[xy,z],handle_count=len(handle))
 print('estimate',r['goal'],axis,right-left,table)
 return r['goal'],axis
def execute(state,camera,step,capture,r):
 result=perceive(camera,state,r)
 if result is None:return 'missing handle'
 target,axis=result
 p=r['cloud'];dist=np.linalg.norm(p[:,:2]-target[:2],axis=1)
 local=p[dist<.15]
 clearance=max(np.max(local[:,2])+.055,target[2]+.09)
 # Finger pads relative to panda_hand, including the robot finger link offset.
 carve=(dist<.047)&(p[:,2]>r['table']+.004)&(p[:,2]<target[2]+.028)
 r['excluded']=p[:0]
 for phase,z in [('approach',clearance),('descend',target[2])]:
    if phase=='descend':r['excluded']=p[carve]
    for direction in (-1,1):
        x,y=axis*direction
        rot=R.from_matrix([[x,y,0],[y,-x,0],[0,0,-1]])
        tcp=np.r_[target[:2],z]
        goal=np.r_[tcp+[0,0,.0934],rot.as_quat()[[3,0,1,2]]]
        entry=dict(phase=phase,target=tcp,t=state()['t'],goal=goal)
        r['routes'].append(entry)
        plan=call('cu',q=state()['q'],points=p if phase=='approach' else p[~carve],goal=goal)
        if 'reason' in plan:
            entry['rejection']=str(plan['reason']);print(entry);continue
        hand=plan['hand'];entry['path']=hand[:,:3]+R.from_quat(hand[:,[4,5,6,3]]).as_matrix()[:,:,2]*.0934
        path=plan['path'];print(phase,len(path))
        for q in path[1::2]:
            step(q,-1,phase)
            for _ in range(10):
                if abs(state()['q']-q).max()<.026:break
                step(q,-1,phase)
        for _ in range(32):
            step(path[-1],-1,phase)
            if abs(state()['q']-path[-1]).max()<.0015:break
        if abs(state()['q']-path[-1]).max()>.009:return 'tracking failure'
        capture(phase);print('arrival',state()['tcp'],state()['t'])
        break
    else:return 'no feasible '+phase
 for _ in range(32):step(path[-1],1,'close')
 return 'no bilateral contact'

