from percept import *
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

def choose(name,d,masks,pts):
    boxes=[np.array(b) for l,b in zip(d['text_labels'],d['boxes']) if name in l]
    def score(v):
        a=np.array(v['box'])
        return v['score']+.5*max([0]+[np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()/np.maximum(1,np.maximum(a[2:],b[2:])-np.minimum(a[:2],b[:2])).prod() for b in boxes])
    for v in sorted(masks,key=score,reverse=True):
        mask=np.frombuffer(base64.b64decode(v['mask_base64']),bool).reshape(v['shape'])
        p=pts[mask];p=p[np.isfinite(p).all(1)]
        if len(p)>60 and score(v)>.18:
            center=np.median(p,0)
            p=p[np.linalg.norm(p-center,axis=1)<.19]
            if name=='plate':
                if len(p)<100: continue
                span=np.ptp(np.percentile(p,[10,90],axis=0),axis=0)
                if min(span[:2])<2*span[2]:continue
            return p
    return np.empty((0,3))

def route(q,goal,R,cloud,held):
    req=dict(base_frame='panda_link0',model='panda',arm='arm',joint_positions=dict(arm=q),joint_names=dict(arm=[f'panda_joint{i}' for i in range(1,8)]),base_transforms=dict(arm=np.eye(4)),end_effector_links=dict(arm='panda_hand'),scene_points_base64=enc(cloud.astype('f')),voxel_size_m=.008,held=held,target=dict(type='pose',position=goal-R[:,2]*.0965,quaternion_wxyz=np.roll(Rotation.from_matrix(R).as_quat(),1)))
    try:return np.array(api('route',req)['q'])
    except urllib.error.HTTPError as e:
        txt=e.read().decode();print('plan error',txt[:1000],flush=True)
        if e.code!=422:raise RuntimeError(txt)
        return None

def run(obs,act,log):
    o=obs()
    pts,cloud=process(o)
    masks={name:choose(name,d,m,pts) for name,d,m in detect(o)}
    b,p,h=[masks[k] for k in ('banana','plate','hand')]
    if min(map(len,(b,p,h)))<50:return 'missing perception'
    log('accepted',masks)
    flat=np.median(p,0)
    a=np.linalg.eigh(np.cov(b[:,:2].T))[1][:,-1]
    if a[1]<0:a=-a
    a=np.r_[a,0.]
    down=np.array([0.,0.,-1.])
    R=np.stack([a,np.cross(down,a),down],axis=1)
    mid=np.median(b,axis=0)
    core=b[abs((b-mid)@a)<.021]
    lo,hi=np.percentile(core,[3,97],axis=0)
    grab=(hi+lo)*.5
    grab[0]+=.009
    grab[2]=hi[2]-.019
    length=np.ptp(np.percentile((b-grab)@a,[1,99]))
    spheres=[[float(x),0.,.098,float(np.hypot(length/8,(hi[0]-lo[0])/2))] for x in np.linspace(-.375,.375,4)*length]
    cloud=cloud[(np.linalg.norm(cloud,axis=1)<1.)&(cloud[:,2]>-.04)]
    obj=cKDTree(b).query(cloud)[0]<.012
    contact=cloud[~obj]
    high=max(grab[2],np.percentile(h[:,2],99),np.percentile(p[:,2],99))+.096
    up=grab.copy();up[2]=high
    put=flat.copy();put[2]=high
    drop=put.copy();drop[2]=np.percentile(p[:,2],95)+.059
    print('targets',grab,flat,up,put,drop,spheres,flush=True)
    def move(tag,goal,grip,world,carrying=False):
        nonlocal o
        plan=route(o['q'],goal,R,world,spheres if carrying else None)
        if plan is None:return False
        T=np.array(api('fk',dict(q=plan))['T'])
        path=T[:,:3,3]+T[:,:3,2]*.0965
        log('route',dict(tag=tag,time=o['time'],cloud=world,goal=goal,path=path,accepted=True,attached=spheres if carrying else []))
        idx=min(1,len(plan)-1)
        for j in range(160):
            while idx<len(plan)-1 and abs(plan[idx+1]-o['q']).max()<(.095 if carrying or tag=="grasp" else .14):idx+=1
            if idx<len(plan)-1 and abs(plan[idx]-o["q"]).max()<.027:idx+=1
            err=plan[idx]-o['q']
            if idx==len(plan)-1 and abs(err).max()<.004:break
            o=act(np.r_[np.clip(err/.14,-1,1),grip],tag)
        print(tag,o['time'],o['tcp'],o['width'],flush=True)
        return np.linalg.norm(o['tcp']-goal)<.015
    if not move('approach',up,-1,cloud):return 'approach failed'
    if not move('align',grab-down*.039,-1,contact):return 'align failed'
    if not move('grasp',grab,-1,contact):return 'grasp failed'
    for i in range(22):o=act(np.r_[np.zeros(7),1.],'close')
    # The fruit initially rests on the protected palm. Exempt only
    # measured support voxels touching the carried envelope during separation.
    centers=grab+np.asarray(spheres)[:,:3]@R.T-.0965*R[:,2]
    near=cKDTree(centers).query(contact)[0]<spheres[0][3]+.021
    support=near & (contact[:,2]<grab[2]+.006) & (cKDTree(h).query(contact)[0]<.021)
    print('support patch',support.sum(),flush=True)
    if not move('lift',up,1,contact[~support],True):return 'lift failed'
    if not move('carry',put,1,contact,True):return 'carry failed'
    if not move('lower',drop,1,contact,True):return 'lower failed'
    for i in range(36):o=act(np.r_[np.zeros(7),-1.],'release')
    return 'release without goal'
