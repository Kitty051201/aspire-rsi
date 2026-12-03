"""Same-feature RGB-D holding evidence; LK helpers reused from book_rsi5/instance_tracker.py."""
import cv2
import numpy as np

def gray_image(camera):
    rgb=np.asarray(camera.rgb)
    if np.issubdtype(rgb.dtype,np.floating):
        rgb=np.rint(np.clip(rgb,0,1)*255).astype(np.uint8)
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)

def features(gray,mask):
    interior=cv2.erode(mask.astype(np.uint8)*255,np.ones((3,3),np.uint8))
    return cv2.goodFeaturesToTrack(gray,maxCorners=100,qualityLevel=.005,
        minDistance=3,mask=interior,blockSize=3)

def project_pixels(camera,pixels):
    xy=np.asarray(pixels,dtype=float).reshape(-1,2)
    height,width=camera.depth_m.shape
    inside=(xy[:,0]>=1)&(xy[:,0]<width-1)&(xy[:,1]>=1)&(xy[:,1]<height-1)
    ix=np.clip(np.rint(xy[:,0]).astype(int),0,width-1)
    iy=np.clip(np.rint(xy[:,1]).astype(int),0,height-1)
    z=np.asarray(camera.depth_m)[iy,ix];valid=inside&np.isfinite(z)&(z>0)
    k=np.asarray(camera.intrinsics)
    local=np.column_stack(((xy[:,0]-k[0,2])*z/k[0,0],(xy[:,1]-k[1,2])*z/k[1,1],z))
    m=camera.camera_pose.as_matrix();world=local@m[:3,:3].T+m[:3,3]
    return world,valid


class HoldingFlow:
    def __init__(self):
        self.label=None;self.tracks={};self.anchor_eef=None;self.anchor_time=None

    def select(self,observation,name,segmentation,label):
        if label!=self.label:
            self.label=label;self.tracks={};self.anchor_eef=None
        camera=observation.cameras[name];gray=gray_image(camera)
        if float(segmentation.score)<.25:return {'ok':False,'reason':'weak_initial_mask'}
        pts=features(gray,segmentation.mask)
        if pts is None:return {'ok':False,'reason':'no_RGB_features'}
        world,valid=project_pixels(camera,pts)
        if valid.sum()<8:return {'ok':False,'reason':'insufficient_RGBD_features'}
        self.tracks[name]={'pixels':pts[valid].copy(),'world':world[valid],
            'gray':gray,'stamp':float(camera.timestamp_s),'visible':True,'anchor':None,
            'reason':'selected_object_RGBD_seed','quality':1.0}
        return {'ok':True,'camera':name,'features':int(valid.sum()),'label':label}

    def advance(self,observation):
        for name,t in self.tracks.items():
            camera=observation.cameras.get(name)
            if camera is None:continue
            stamp=float(camera.timestamp_s)
            if stamp==t['stamp']:continue
            t['visible']=False;t['reason']='optical_flow_unresolved'
            if stamp-t['stamp']>1.0:
                t['reason']='track_gap_exceeds_one_second';continue
            current=gray_image(camera);old=t['pixels']
            if len(old)<8:continue
            new,fwd,_=cv2.calcOpticalFlowPyrLK(t['gray'],current,old,None,winSize=(21,21),maxLevel=3)
            if new is None:continue
            back,bwd,_=cv2.calcOpticalFlowPyrLK(current,t['gray'],new,None,winSize=(21,21),maxLevel=3)
            if back is None:continue
            world,depth_ok=project_pixels(camera,new)
            good=(fwd.ravel()>0)&(bwd.ravel()>0)&(np.linalg.norm(back-old,axis=2).ravel()<1.5)&depth_ok
            indices=np.flatnonzero(good)
            if len(indices)<8:continue
            transform,inliers=cv2.estimateAffinePartial2D(old[indices].reshape(-1,2),new[indices].reshape(-1,2),method=cv2.RANSAC,ransacReprojThreshold=2)
            if transform is None or inliers is None:continue
            indices=indices[inliers.ravel()>0]
            if len(indices)<8 or not .65<float(np.linalg.norm(transform[:,0]))<1.55:continue
            delta=world[indices]-t['world'][indices]
            residual=np.linalg.norm(delta-np.median(delta,axis=0),axis=1)
            indices=indices[residual<.015]
            if len(indices)<8 or len(indices)<.5*len(old):continue
            if t['anchor'] is not None:t['anchor']=t['anchor'][indices]
            t.update(pixels=new[indices].copy(),world=world[indices],gray=current,
                stamp=stamp,visible=True,reason='bidirectional_LK_with_measured_depth',quality=len(indices)/len(old))

    def anchor(self,observation):
        self.advance(observation);self.anchor_eef=np.asarray(observation.robot_state.end_effector_poses['primary'].position)
        self.anchor_time=max(float(c.timestamp_s) for c in observation.cameras.values())
        cameras=[]
        for name,t in self.tracks.items():
            fresh=abs(float(observation.cameras[name].timestamp_s)-t['stamp'])<1e-6
            t['anchor']=t['world'].copy() if t['visible'] and fresh else None
            if t['anchor'] is not None:cameras.append(name)
        return {'ok':bool(cameras),'cameras':cameras,'features':{n:len(self.tracks[n]['pixels']) for n in cameras},'basis':'same_features_before_gripper_closure'}

    def evidence(self,observation,minimum_rise):
        self.advance(observation)
        robot=observation.robot_state;aperture=float(robot.gripper_positions['primary'])
        result={'gripper_position':aperture,'visible':False,'verified':False,'capture_supported':False,
            'basis':'RGBD_optical_flow_insufficient_evidence','views':[]}
        if self.anchor_eef is None:return result
        hand_delta=np.asarray(robot.end_effector_poses['primary'].position)-self.anchor_eef
        for name,t in self.tracks.items():
            fresh=abs(float(observation.cameras[name].timestamp_s)-t['stamp'])<1e-6
            if not t['visible'] or not fresh or t['anchor'] is None or len(t['world'])<8:continue
            deltas=t['world']-t['anchor'];delta=np.median(deltas,axis=0)
            residual=float(np.median(np.linalg.norm(deltas-delta,axis=1)))
            coupled=float(np.linalg.norm(delta-hand_delta))<.025
            verified=bool(delta[2]>minimum_rise and hand_delta[2]>minimum_rise and coupled and residual<.012 and .10<aperture<.95)
            result['views'].append({'camera':name,'observed_rise_m':float(delta[2]),
                'displacement_m':delta.tolist(),'hand_displacement_m':hand_delta.tolist(),
                'relative_motion_error_m':float(np.linalg.norm(delta-hand_delta)),
                'rigid_motion_residual_m':residual,'features':len(deltas),'verified':verified,
                'observed_center':np.median(t['world'],axis=0).tolist(),
                'horizontal_error_m':float(np.linalg.norm(delta[:2]-hand_delta[:2]))})
        if result['views']:
            best=max(result['views'],key=lambda v:(v['verified'],v['features']))
            result.update({k:best[k] for k in ('observed_rise_m','observed_center','horizontal_error_m','verified')})
            result.update(visible=True,capture_supported=best['verified'],basis='same_feature_RGBD_rise_and_hand_comotion')
        return result
