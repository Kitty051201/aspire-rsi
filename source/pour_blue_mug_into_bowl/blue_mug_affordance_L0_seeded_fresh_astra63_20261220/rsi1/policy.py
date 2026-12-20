import io,json,urllib.request,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
def rpc(port,im=None,box=None,path='/',**x):
    b=io.BytesIO()
    if im is not None:Image.fromarray(im).save(b,format='PNG')
    else:np.savez(b,**x)
    r=urllib.request.Request('http://127.0.0.1:'+str(port)+path,data=b.getvalue(),headers={'Box':json.dumps(box)})
    with urllib.request.urlopen(r,timeout=240) as h:return dict(np.load(io.BytesIO(h.read())))
def perceive(x):
    rgb=x['rgb']; H,W=rgb.shape[:2]
    d=rpc(12812,rgb);print('dino',d)
    x1,y1,x2,y2=d['boxes'][np.argmax(d['scores'])].astype(float)
    s=rpc(12814,rgb,[(x1+x2)/(2*W),(y1+y2)/(2*H),(x2-x1)/W,(y2-y1)/H])
    print('sam',s['scores'])
    m=s['masks'][np.argmax(s['scores'])]
    v=rpc(12818,path='/map',**x)
    y,u=np.indices((H,W))
    rays=np.stack([u,y,np.ones_like(u)],-1)@np.linalg.inv(x['K']).T@x['T'][:3,:3].T
    xyz=rays*v['clean'][...,None]+x['T'][:3,3]
    return xyz,m,v
def solve(observe,act,log,record):
    x=observe('initial')
    xyz,m,v=perceive(x)
    p=xyz[m&(v['clean']>0)]
    rim=p[p[:,2]>np.percentile(p[:,2],90)]
    z=least_squares(lambda a:np.linalg.norm(rim[:,:2]-a[:2],axis=1)-a[2],np.r_[np.mean(rim[:,:2],axis=0),np.std(rim[:,0])],loss='soft_l1',f_scale=.002).x
    h=p[(np.linalg.norm(p[:,:2]-z[:2],axis=1)>z[2]+.01)&(p[:,2]>np.median(p[:,2]))]
    log('fit',rim=z,n_handle=len(h),n_valid=len(p),n_map=len(v['cloud']),robot_removed=int(v['robot'].sum()))
    if len(h)<5:return 'no_visible_handle'
    high=np.median(h,axis=0)
    axis=z[:2]-high[:2];axis/=np.linalg.norm(axis)
    rot=np.array([[axis[0],axis[1],0],[axis[1],-axis[0],0],[0,0,-1.]])
    quat=np.roll(Rotation.from_matrix(rot).as_quat(),1)
    pad=high-[0,0,.024];pad[:2]-=.006*axis
    goal=pad+[0,0,.097]
    scene=v['cloud']
    for tag,target in [('above',goal+[0,0,.09]),('grasp',goal)]:
        keep=np.ones(len(scene),bool)
        if tag=='grasp':
            local=(scene-pad)@rot
            keep=~((np.abs(local[:,0])<.026)&(np.abs(local[:,1])<.06)&(np.abs(local[:,2])<.036))
        out=rpc(12818,path='/plan',q=x['q'],cloud=scene[keep],p=target,quat=quat)
        log(tag,target=target,quat=quat,excluded=int((~keep).sum()),problem=str(out.get('problem','')))
        record(scene,keep,target,out)
        if 'problem' in out:return 'plan_failed_'+tag
        path=out['path']
        log('planned_path',path=path)
        for j in range(200):
            nearest=np.argmin(np.linalg.norm(path-x['q'],axis=1))
            dif=path[nearest:]-x['q']
            idx=np.flatnonzero(abs(dif).max(1)>=.045)
            cmd=dif[idx[0] if len(idx) else -1]
            if np.max(abs(path[-1]-x["q"]))<.005 and np.linalg.norm(x["tcp"]-target+[0,0,.097])<.0025:break
            x=act(np.r_[np.clip(cmd/.05,-1,1),-1],tag)
        x=observe(tag)
        log('arrival',tcp=x['tcp'],target=target-[0,0,.097],joints=x['q'])
        if np.linalg.norm(x['tcp']-target+[0,0,.097])>.012:return 'tracking_error'
    for k in range(35):x=act(np.r_[np.clip((path[-1]-x['q'])/.05,-1,1),1.],'closing')
    return 'no_goal_after_closing'
