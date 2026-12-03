"""Episode-local single-book RGB tracking over public camera observations only.

SAM3 supplies initial masks and optional point-based refinements. OpenCV LK
correspondences propagate the selected book mask between successive public RGB frames.
This is NOT the SAM3 native video/memory predictor.
"""
import json
from pathlib import Path
import cv2
import numpy as np
from cap_harness.contracts import Segmentation, SegmentationSet
from cap_harness.errors import ApiError, ErrorCode
from cap_harness.providers.sam3.client import Sam3Provider


def mask_iou(first, second):
    union=np.count_nonzero(first | second)
    return float(np.count_nonzero(first & second)/union) if union else 0.0


def gray_image(camera):
    rgb=np.asarray(camera.rgb)
    if np.issubdtype(rgb.dtype,np.floating):
        rgb=np.rint(np.clip(rgb,0,1)*255).astype(np.uint8)
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)


def features(gray,mask):
    interior=cv2.erode(mask.astype(np.uint8)*255,np.ones((3,3),np.uint8))
    return cv2.goodFeaturesToTrack(gray,maxCorners=100,qualityLevel=.005,
        minDistance=3,mask=interior,blockSize=3)


def world_samples(camera,mask):
    y,x=np.nonzero(mask)
    stride=max(1,len(x)//120)
    x,y=x[::stride],y[::stride]
    z=np.asarray(camera.depth_m)[y,x]
    good=np.isfinite(z)&(z>0)
    x,y,z=x[good],y[good],z[good]
    k=np.asarray(camera.intrinsics)
    local=np.column_stack(((x-k[0,2])*z/k[0,0],(y-k[1,2])*z/k[1,1],z))
    matrix=camera.camera_pose.as_matrix()
    return local@matrix[:3,:3].T+matrix[:3,3]


def depth_supported_seed(camera,points):
    matrix=camera.camera_pose.as_matrix()
    local=(points-matrix[:3,3])@matrix[:3,:3]
    k=np.asarray(camera.intrinsics)
    height,width=camera.depth_m.shape
    candidates=[]
    for x,y,z in local:
        if z<=.02:
            continue
        u,v=k[0,0]*x/z+k[0,2],k[1,1]*y/z+k[1,2]
        if not (1<=u<width-1 and 1<=v<height-1):
            continue
        depth=float(camera.depth_m[int(v),int(u)])
        if np.isfinite(depth) and abs(depth-z)<.02:
            candidates.append([u,v])
    return np.median(candidates,axis=0) if len(candidates)>=5 else None


def segmentation(mask,quality,camera):
    x,y,w,h=cv2.boundingRect(mask.astype(np.uint8))
    return Segmentation(mask=mask.astype(bool),label="book",score=float(quality),
        camera_name=camera.frame,frame=camera.frame,
        box_xyxy=np.array([x,y,x+w,y+h],dtype=float))


class InstanceTracker:
    def __init__(self):
        self.cameras={}
        self.events=[]
        self.frames=0
        self.text_initializations=0
        self.held_track=None
        self.held_anchor=None

    def camera_state(self,camera):
        return self.cameras.setdefault(camera.frame,{'tracks':[], 'established':False,'stamp':None})

    def event(self,track,state,camera,reason):
        if track.get('state')!=state:
            self.events.append({'state':state,'camera':camera.frame,
                'timestamp_s':float(camera.timestamp_s),'reason':reason})
        track['state']=state

    def seed(self,camera,masks):
        data=self.camera_state(camera)
        gray=gray_image(camera)
        for candidate in masks:
            if candidate.score<.25 or np.count_nonzero(candidate.mask)<40:
                continue
            public_points=world_samples(camera,candidate.mask)
            if len(public_points)<15:
                continue
            center=np.median(public_points,axis=0)
            if not (0.1<center[0]<1.2 and abs(center[1])<0.8 and -.08<center[2]<.5):
                continue
            matches=[track for track in data['tracks'] if mask_iou(track['mask'],candidate.mask)>.45]
            if matches:
                track=max(matches,key=lambda t:mask_iou(t['mask'],candidate.mask))
            elif len(data['tracks'])<1 and not data['established']:
                track={}
                data['tracks'].append(track)
            else:
                continue
            track.update(mask=np.asarray(candidate.mask,dtype=bool).copy(),gray=gray.copy(),
                points=features(gray,candidate.mask),quality=float(candidate.score),stamp=float(camera.timestamp_s),
                world=world_samples(camera,candidate.mask),refined_stamp=float(camera.timestamp_s))
            self.event(track,'visible',camera,'SAM3_initial_instance_mask')
        data['established']=len(data['tracks'])==1
        return self.outputs(camera)

    def advance(self,camera,robot_state=None):
        data=self.camera_state(camera)
        if robot_state is not None and data['tracks']:
            eef=np.asarray(robot_state.end_effector_poses['primary'].position,dtype=float)
            aperture=float(robot_state.gripper_positions['primary'])
            if self.held_track is None and aperture<.90:
                nearby=sorted([(np.linalg.norm(np.median(t['world'],axis=0)-eef),t) for t in data['tracks']
                    if len(t.get('world',[]))>=10],key=lambda item:item[0])
                if nearby and nearby[0][0]<.18 and (len(nearby)==1 or nearby[1][0]-nearby[0][0]>.04):
                    self.held_track=nearby[0][1]
                    self.held_anchor=robot_state.end_effector_poses['primary'].as_matrix().copy()
            for track in data['tracks']:
                if track is self.held_track:
                    hand=robot_state.end_effector_poses['primary'].as_matrix()
                    local=(track['world']-self.held_anchor[:3,3])@self.held_anchor[:3,:3]
                    track['predicted_world']=local@hand[:3,:3].T+hand[:3,3]
                    if aperture>=.94:
                        track['world']=track.pop('predicted_world')
                        self.held_track=None
                        self.held_anchor=None
        stamp=float(camera.timestamp_s)
        if data['stamp']==stamp:
            return
        data['stamp']=stamp
        self.frames+=1
        current=gray_image(camera)
        for track in data['tracks']:
            if track['stamp']==stamp:
                continue
            points=track['points']
            if points is None or len(points)<6:
                self.event(track,'occluded',camera,'insufficient_correspondences_track_retained')
                continue
            moved,forward,_=cv2.calcOpticalFlowPyrLK(track['gray'],current,points,None,
                winSize=(21,21),maxLevel=3)
            if moved is None:
                self.event(track,'occluded',camera,'flow_unavailable_track_retained')
                continue
            returned,backward,_=cv2.calcOpticalFlowPyrLK(current,track['gray'],moved,None,
                winSize=(21,21),maxLevel=3)
            if returned is None:
                self.event(track,'occluded',camera,'reverse_flow_unavailable')
                continue
            good=(forward.ravel()>0)&(backward.ravel()>0)&(np.linalg.norm(returned-points,axis=2).ravel()<1.5)
            old=points[good].reshape(-1,2)
            new=moved[good].reshape(-1,2)
            if len(old)>=2:
                track['predicted_pixel']=np.median(new,axis=0)
            if len(old)<6:
                self.event(track,'occluded',camera,'inconsistent_flow_track_retained')
                continue
            transform,inliers=cv2.estimateAffinePartial2D(old,new,method=cv2.RANSAC,ransacReprojThreshold=2)
            if transform is None or inliers is None:
                self.event(track,'occluded',camera,'motion_fit_unresolved')
                continue
            quality=float(np.count_nonzero(inliers)/len(points))
            scale=float(np.linalg.norm(transform[:,0]))
            if quality<.5 or not .65<scale<1.55:
                self.event(track,'occluded',camera,'ambiguous_motion_track_retained')
                continue
            height,width=current.shape
            mask=cv2.warpAffine(track['mask'].astype(np.uint8),transform,(width,height),flags=cv2.INTER_NEAREST)>0
            if np.count_nonzero(mask)<40:
                self.event(track,'occluded',camera,'instance_out_of_view_track_retained')
                continue
            track.update(mask=mask,gray=current.copy(),points=features(current,mask),quality=quality,stamp=stamp)
            self.event(track,'visible',camera,'temporal_correspondence_restored')

    def refine(self,camera,provider):
        """Refresh a propagated mask without asking for the class name again."""
        data=self.camera_state(camera)
        for track in data['tracks']:
            if track.get('refined_stamp')==float(camera.timestamp_s):
                continue
            track['refined_stamp']=float(camera.timestamp_s)
            # Every observation query may refine shape, but the selected book is retained.
            pts=track.get('points')
            predicted=track.get('predicted_world',track.get('world'))
            registered_seed=depth_supported_seed(camera,predicted) if predicted is not None and len(predicted)>=10 else None
            center=registered_seed
            if center is None and track.get('state')=='visible' and pts is not None and len(pts)>=6:
                center=track.get('predicted_pixel',np.median(pts.reshape(-1,2),axis=0))
            if center is None:
                continue
            found=provider.segment_points(camera,center[None,:])
            if not found.ok:
                continue
            options=[s for s in found.segmentations if s.score>=.5 and (registered_seed is not None or mask_iou(s.mask,track['mask'])>=.25)
                and .4<=np.count_nonzero(s.mask)/max(1,np.count_nonzero(track['mask']))<=2.0]
            if not options:
                continue
            best=max(options,key=lambda s:mask_iou(s.mask,track['mask']))
            if any(other is not track and mask_iou(best.mask,other['mask'])>.5 for other in data['tracks']):
                continue
            current=gray_image(camera)
            track.update(mask=np.asarray(best.mask,dtype=bool).copy(),gray=current,
                points=features(current,best.mask),quality=float(best.score),stamp=float(camera.timestamp_s))
            if track is not self.held_track:
                track['world']=world_samples(camera,best.mask)
            self.event(track,'visible',camera,'depth_supported_point_relocalization_same_book')

    def outputs(self,camera):
        data=self.camera_state(camera)
        visible=[segmentation(t['mask'],t['quality'],camera)
            for t in data['tracks'] if t.get('state')=='visible']
        diagnostics={'mode':'persistent_LK_RGB_tracking_with_SAM3_point_refinement',
            'tracking_states':[t.get('state') for t in data['tracks']],
            'score_type':'temporal_correspondence_or_prompt_mask_quality'}
        if not visible:
            # Empty segmentation is recoverable absence, not a successful set.
            # Retain the selected book track; during bootstrap the caller can try its
            # next alias, while an occluded tracker can relocalize the same book.
            reason='tracked_instances_temporarily_not_visible' if data['tracks'] else 'no_confident_initial_instance'
            return SegmentationSet(ok=False,error=ApiError(code=ErrorCode.NO_SEGMENTATION,
                message=reason,recoverable=True,details={'tracking_states':diagnostics['tracking_states']}),diagnostics=diagnostics)
        return SegmentationSet(ok=True,segmentations=visible,diagnostics=diagnostics)


def install_tracking(runner,adapter_class):
    cv2.setNumThreads(1)
    active=[]
    class TrackingProvider(Sam3Provider):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.tracker=InstanceTracker()
            active[:]=[self]
        def segment_text(self,camera,query):
            if query not in ('black book','book'):
                return super().segment_text(camera,query)
            self.tracker.advance(camera)
            data=self.tracker.camera_state(camera)
            if not data['established']:
                result=super().segment_text(camera,query)
                self.tracker.text_initializations+=1
                if result.ok:
                    return self.tracker.seed(camera,result.segmentations)
                return result
            self.tracker.refine(camera,super())
            return self.tracker.outputs(camera)
    class TrackingAdapter(adapter_class):
        def step(self,action):
            out=super().step(action)
            self.tracking_step=getattr(self,'tracking_step',0)+1
            if active and self.tracking_step%4==0:
                observation=self.get_observation()
                if 'agentview' in observation.cameras:
                    active[0].tracker.advance(observation.cameras['agentview'],observation.robot_state)
            return out
    runner.Sam3Provider=TrackingProvider
    runner.LiberoAdapter=TrackingAdapter
    return active


def save_tracking(active,destination):
    if not active:
        return
    tracker=active[0].tracker
    trace=Path(destination)/'trace'
    trace.mkdir(parents=True,exist_ok=True)
    with (trace/'instance_tracking.jsonl').open('w') as handle:
        handle.write(json.dumps({'kind':'summary','observed_frames':tracker.frames,
            'initial_text_calls':tracker.text_initializations,'native_SAM3_video_memory':False})+'\n')
        for event in tracker.events:
            handle.write(json.dumps(event)+'\n')
