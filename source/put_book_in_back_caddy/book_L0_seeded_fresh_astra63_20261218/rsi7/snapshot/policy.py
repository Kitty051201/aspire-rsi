from geometry import groups,planar
from perceive import *
class Stop(Exception):pass
def rect(x):
    center,(w,h),deg=cv2.minAreaRect(np.float32(x[:,:2]))
    yaw=np.deg2rad(deg)+(np.pi/2 if w<h else 0)
    yaw=(yaw+np.pi/2)%np.pi-np.pi/2
    return np.array(center),max(w,h),min(w,h),yaw
def hand(a):return R.from_euler('z',a).as_matrix()@np.diag([1,-1,-1])
def norm(x):return np.linalg.norm(x)
def clip(x,s):return x/max(1,norm(x)/s)
def solve(io):
    cloud,pts,info=sense(**io.observe())
    if any(len(cloud[p])<40 for p in prompts[1:4]):raise Stop('low_visibility')
    b,c,v,box,mug=[cloud[p] for p in prompts]
    # Reject ungrounded boxes before carving anything from the planner scene.
    def plausible(a):
        if len(a)<70:return False
        z0,z1=np.percentile(a[:,2],[2,98])
        xy,length,thickness,_=rect(a[a[:,2]>z1-.022])
        return length>2*thickness and .65*length<z1-z0<2.7*length and thickness>.006 and np.linalg.norm(xy)<1 and np.linalg.norm(xy-np.median(v[:,:2],axis=0))>length*.6
    if not plausible(b):
        valid=cloud['valid_xyz']
        table,parts=planar(valid[:,None,:],np.ones((len(valid),1)))
        options=[a for a in parts if plausible(a) and abs(np.percentile(a[:,2],2)-table)<.035]
        io.note('book_recovery',candidates=[len(x) for x in options],table=table)
        if not options:raise Stop('no_supported_book')
        b=max(options,key=len)
    top=np.percentile(b[:,2],98);floor=np.percentile(b[:,2],2)
    center,L,W,yaw=rect(b[b[:,2]>top-.022])
    rim=np.percentile(c[:,2],98)
    rims=groups(c[(c[:,2]>rim-.03)&(c[:,2]<rim+.015)],.014)
    if not rims:raise Stop('no_coherent_rim')
    mid,A,B,axis=rect(np.concatenate(rims))
    # The rear half of the divided middle bay lies against the taller long wall.
    u=np.array([np.cos(axis),np.sin(axis)]);normal=np.array([-u[1],u[0]])
    middle=c[np.abs((c[:,:2]-mid)@u)<A*.10]
    widths=(middle[:,:2]-mid)@normal
    sign=np.sign(np.median(widths[middle[:,2]>rim-.02]))
    inner=widths[np.abs(widths)<B*.28]
    divider=np.median(inner) if len(inner)>8 else 0.
    slot=mid+normal*((sign*B*.5+divider)/2)
    grasp=top-min(.026,(top-floor)*.22)
    io.note('geometry',depth=info,book=[*center,L,W,yaw,top,floor],organizer=[*mid,A,B,axis,rim],slot=slot)
    if not (.006<W<.075 and W<L and L<A and top>floor):raise Stop('ambiguous_geometry')
    tree=cKDTree(b)
    scene=pts[(pts[:,2]>floor-.018)&(pts[:,2]<max(v[:,2])+.25)&(tree.query(pts)[0]>.018)]
    obs=cKDTree(scene)
    io.map(scene)
    state=io.state()
    pos,M=call('cu',op='fk',q=state['q'])
    delta=M[0].T@state['M'];offset=M[0].T@(state['tcp']-pos[0])
    closed=False
    held=np.stack(np.meshgrid(np.linspace(-L/2,L/2,9),np.linspace(-W/2,W/2,4),np.linspace(grasp-top,grasp-floor,14)),axis=-1).reshape(-1,3)
    def servo(p,rot):
        st=io.state();dp=p-st['tcp'];dr=R.from_matrix(rot@delta@st['M'].T).as_rotvec()
        io.step(np.r_[clip(dp,.024)/2,clip(dr,.115)/2,1 if closed else -1])
    def go(stage,point,a,carry=False):
        io.stage(stage)
        target=hand(a)
        p=np.array(point)
        res=call('cu',op='plan',q=io.state()['q'],p=p-target@offset,M=target,pts=scene)
        if isinstance(res,str):
            io.note('rejected',reason=res);raise Stop('no_plan_'+stage)
        qs,ps,ms=res
        tcp=ps+ms@offset
        io.route(tcp,p,False)
        if carry:
            sweep=(held[None]@ms.transpose(0,2,1))+tcp[:,None]
            samples=sweep.reshape(-1,3)
            if stage=='lift':
                support=(samples[:,2]<floor+.013)&(np.linalg.norm(samples[:,:2]-center,axis=1)<np.hypot(L,W)*.55)
                samples=samples[~support]
            clearance=obs.query(samples)[0].min()
            io.note('clearance',distance=clearance)
            if clearance<.006:raise Stop('payload_clearance_'+stage)
        io.route(tcp,p,True)
        io.note('route',target=p,waypoints=tcp,joints=qs)
        last=0
        for i in range(1,len(tcp)):
            if i<len(tcp)-1 and norm(tcp[i]-tcp[last])<.006 and norm(ms[i]-ms[last])<.045:continue
            for _ in range(10):
                servo(tcp[i],ms[i])
                st=io.state()
                if norm(tcp[i]-st['tcp'])<.011 and norm(ms[i]@delta-st['M'])<.12:break
            last=i
        for _ in range(9):
            servo(p,target)
            if norm(io.state()['tcp']-p)<.002:break
        io.note('arrival',actual=io.state()['tcp'],error=norm(io.state()['tcp']-p))
        if norm(io.state()['tcp']-p)>.012:raise Stop('tracking_'+stage)
        io.snap()
    # Shift to the book side of the protected column before extending.
    column=np.median(v[:,:2],axis=0)
    sign=np.sign(center[1]-column[1])
    side=center[1]+sign*min(.05,L*.4)
    go('flank',[min(state['tcp'][0],column[0]-.16),side,max(state['tcp'][2],top+.09)],yaw)
    go('approach',[*center,top+.064],yaw)
    go('descend',[*center,grasp],yaw)
    closed=True;io.stage('close')
    for _ in range(14):servo(np.r_[center,grasp],hand(yaw))
    io.snap()
    high=rim+(grasp-floor)+.044
    go('lift',[*center,high],yaw,True)
    data=io.observe()
    # Verify the observed lower book moves with the hand, outside the robot mask.
    dep,_,stats=call('cu',op='map',**data)
    Y,X=np.indices(dep.shape)
    xyz=(np.stack((X,Y,np.ones_like(X)),axis=-1)@np.linalg.inv(data['K']).T*dep[...,None])@data['T'][:3,:3].T+data['T'][:3,3]
    local=(xyz-io.state()['tcp'])@hand(yaw)
    inside=(np.abs(local[:,:,0])<L*.6)&(np.abs(local[:,:,1])<W*.85)&(local[:,:,2]>.042)&(local[:,:,2]<grasp-floor+.02)&(dep>0)
    io.note('visual_hold',matches=int(inside.sum()),stats=stats)
    if inside.sum()<24:raise Stop('unconfirmed_lift')
    if abs(axis-yaw)>np.pi/2:axis-=np.sign(axis-yaw)*np.pi
    bypass=np.r_[mid[0],center[1],high]
    go('bypass',bypass,yaw,True)
    go('transfer',[*slot,high],axis,True)
    drop=rim+.045
    go('insert',[*slot,drop],axis,True)
    closed=False;io.stage('release')
    for _ in range(28):servo(np.r_[slot,drop],hand(axis))
    io.snap()
    raise Stop('release_without_goal')
