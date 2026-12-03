import os
"""Read-only policy input audit and two external videos; no policy decisions."""
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import inspect,itertools,json,sys
import numpy as np
import cv2
from rsi22_2_runtime import FullArmApi
from held_geometry import StaticEE, transform

ACTIVE=None
COUNTS=Counter()
EVENTS=[]
CLOUDS={}
CANDIDATES=[]
VIEW={'route':[], 'target':None, 'status':'no plan', 'step':0, 'exclusions':[]}
DEST=None

def audit_write():
    # Retention preference: enforce input boundaries without persistent audit reports.
    return

class PublicAdapter:
    def __init__(self,adapter):self.adapter=adapter
    def __getattr__(self,name):
        if name=='native_env':
            caller=inspect.currentframe().f_back
            allowed=caller.f_code.co_name=='__init__' and caller.f_globals.get('__name__')=='held_geometry'
            EVENTS.append({'step':VIEW['step'],'access':name,'caller':caller.f_code.co_name,
                           'module':caller.f_globals.get('__name__'),'classification':'robot_self_model' if allowed else 'blocked'})
            if not allowed:
                audit_write();raise RuntimeError('Policy native environment access blocked')
            native=self.adapter.native_env
            # Expose static model only to the reviewed robot-FK constructor.
            return SimpleNamespace(sim=SimpleNamespace(model=native.sim.model))
        allowed={'get_task_context','get_observation','get_robot_state','step','execute_trajectory','embodiment','action_bounds','control_frequency'}
        if name not in allowed:raise AttributeError(name)
        value=getattr(self.adapter,name)
        if not callable(value):return value
        def call(*a,**kw):
            COUNTS['adapter.'+name]+=1
            return value(*a,**kw)
        return call

def cloud_record(name,points,camera,step):
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points):return
    CLOUDS[name]={'points':points.copy(),'camera':camera,'observed_step':int(step)}

def profile(frame,event,value):
    if event!='return' or 'control_state' not in frame.f_globals:return
    ticks=frame.f_globals['control_state'].get('total_ticks',0)
    name=frame.f_code.co_name;local=frame.f_locals
    if name=='find_soup' and isinstance(value,dict):
        cloud_record(frame.f_globals['control_state']['target'],value['points'],value['camera'],ticks)
    elif name=='find_basket' and isinstance(value,dict):
        cloud_record('basket',local['points'],'agentview',ticks)
    elif name=='configure_scene' and value is True and local.get('accepted_points'):
        cloud_record('billiard_balls',local['accepted_points'],'+'.join(local['accepted_views']),local.get('accepted_observed_step',ticks))

class AuditedApi(FullArmApi):
    def __init__(self,adapter,**kw):
        global ACTIVE
        super().__init__(PublicAdapter(adapter),**kw);ACTIVE=self
    def _segment_text(self,camera_name,text,observation):
        COUNTS['SAM_RGB_text_segmentation']+=1
        return super()._segment_text(camera_name,text,observation)
    def _project_mask(self,*args,**kw):
        COUNTS['RGBD_mask_projection']+=1
        return super()._project_mask(*args,**kw)
    def localize_object(self,query,*,camera_name=None,target_frame=None):
        result=super().localize_object(query,camera_name=camera_name,target_frame=target_frame)
        if result.ok and result.point_cloud is not None:
            pts=np.asarray(result.point_cloud.points)
            if len(pts):
                ix=[int((len(pts)-1)*q) for q in (.02,.98)]
                box=np.sort(pts,axis=0)[ix,:].T.tolist()
                CANDIDATES.append({'box':box,'points':pts.copy(),'camera':camera_name or self.default_camera,'step':VIEW['step']})
        return result
    def configure_protected_obstacles(self,objects):
        result=super().configure_protected_obstacles(objects)
        COUNTS['RGBD_protected_scene_updates']+=1
        VIEW['exclusions']=[{'kind':x['kind'],'box':x['box'].tolist(),'observed_step':VIEW['step']} for x in self._protected_boxes]
        return result
    def configure_held_object(self,box=None):
        COUNTS['observed_held_envelope_updates']+=1
        return super().configure_held_object(box)
    def plan_motion(self,goal,start_joints=None,*,arm='primary',strategy=None,target_point_cloud=None):
        VIEW.update(target=list(goal.position),route=[],status='candidate target')
        COUNTS['full_arm_plan_requests']+=1
        result=super().plan_motion(goal,start_joints,arm=arm,strategy=strategy,target_point_cloud=target_point_cloud)
        VIEW['status']='accepted local trajectory' if result.ok else 'local candidate rejected'
        VIEW['local_attempts']=getattr(self,'_local_attempts',[])
        VIEW['target']=getattr(self,'_local_target',list(goal.position))
        nominal=getattr(self,'_global_route',None)
        nominal_fk=getattr(self,'_global_fk',None)
        VIEW['global_route']=[]
        if nominal is not None and nominal_fk is not None:
            indices=np.unique(np.linspace(0,len(nominal)-1,min(150,len(nominal))).astype(int))
            VIEW['global_route']=[nominal_fk.pose(nominal[i])[:3,3].tolist() for i in indices]
        if result.ok:
            predictor=getattr(self,'_display_fk',None)
            state=self.get_robot_state()
            if predictor is None:predictor=StaticEE(self._adapter);self._display_fk=predictor
            predictor.calibrate(state.joint_positions[arm],state.end_effector_poses[arm])
            joints=result.trajectory.joint_positions
            indices=np.unique(np.linspace(0,len(joints)-1,min(150,len(joints))).astype(int))
            VIEW['route']=[predictor.pose(joints[i])[:3,3].tolist() for i in indices]
        return result
    def step(self,action):
        answer=super().step(action)
        VIEW['step']+=1
        return answer

def projection(camera,points):
    pts=np.asarray(points).reshape(-1,3);m=np.asarray(camera.camera_pose.as_matrix())
    local=(pts-m[:3,3])@m[:3,:3];good=local[:,2]>.02;k=np.asarray(camera.intrinsics)
    z=np.where(good,local[:,2],1.)
    xy=np.column_stack((k[0,0]*local[:,0]/z+k[0,2],k[1,1]*local[:,1]/z+k[1,2]))
    return np.rint(np.clip(xy*768/(2*k[0,2]),-100000,100000)).astype(int),good

def line(image,camera,points,color):
    if len(points)<2:return
    xy,good=projection(camera,points)
    for i in range(len(xy)-1):
        if good[i] and good[i+1]:cv2.line(image,tuple(xy[i]),tuple(xy[i+1]),color,2,cv2.LINE_AA)

def render(camera):
    image=np.full((768,1088,3),(15,22,30),np.uint8)
    for i,(name,cloud) in enumerate(CLOUDS.items()):
        xy,good=projection(camera,cloud['points'][::max(1,len(cloud['points'])//3000)])
        valid=good&(xy[:,0]>=0)&(xy[:,0]<768)&(xy[:,1]>=0)&(xy[:,1]<768)
        image[xy[valid,1],xy[valid,0]]=(100,210,180)
        cv2.putText(image,f'{name}: obs {cloud["observed_step"]}, age {VIEW["step"]-cloud["observed_step"]}',(778,150+i*25),0,.38,(190,220,210),1)
    for obj in VIEW['exclusions']:
        pts=np.array(list(itertools.product(*obj['box'])))
        for i in range(8):
            for bit in (1,2,4):
                j=i^bit
                if j>i:line(image,camera,pts[[i,j]],(240,85,100))
    if VIEW.get('held_box') is not None:
        pts=np.array(list(itertools.product(*VIEW['held_box'])))
        for i in range(8):
            for bit in (1,2,4):
                j=i^bit
                if j>i:line(image,camera,pts[[i,j]],(240,200,60))
    line(image,camera,VIEW.get('global_route',[]),(150,150,150))
    line(image,camera,VIEW['route'],(80,180,255))
    if VIEW['target'] is not None:
        xy,valid=projection(camera,[VIEW['target']])
        if valid[0]:cv2.drawMarker(image,tuple(xy[0]),(100,255,160),cv2.MARKER_STAR,16,2)
    labels=[f'Policy planning | step {VIEW["step"]}',VIEW['status'],'Points: selected RGB-D observations','Red: forecast occupancy + padding','Robot/held swept checks: joint space','Blue: accepted trajectory TCP projection','Star: requested arrival target','Cached clouds retain observation time']
    labels.append('Yellow: current held RGB-D box + 27mm allowance')
    labels.append('Gray: nominal global route, local clearance pending')
    for i,text in enumerate(labels):cv2.putText(image,text,(10,24+i*23),0,.47,(230,235,240),1)
    return image

def install(runner,destination):
    global DEST
    DEST=Path(destination);audit_write()
    runner.CapApi=AuditedApi
    original=runner.RunRecorder
    class Recorder(original):
        def on_reset(self,observation,metadata):
            self.last_observation=observation;self.cloud_versions={};self.last_plan=None
            original.on_reset(self,observation,metadata)
            sys.setprofile(profile)
        def _encode_video_frame(self,observation,step):
            self.last_observation=observation
            # Recorder step is authoritative, including its final stationary frame.
            VIEW['step']=int(step)
            envelope=getattr(ACTIVE,'_held_envelope',None) if ACTIVE is not None else None
            VIEW['held_box']=envelope.display_box(transform(observation.robot_state.end_effector_poses['primary'])).tolist() if envelope is not None else None
            records={}
            for name,cloud in CLOUDS.items():
                key=(name,cloud['observed_step'])
                filename=f'accepted_{name.replace(" ","_")}_{cloud["observed_step"]}.npz'
                if key not in self.cloud_versions:
                    np.savez_compressed(self.root/'trace'/filename,**cloud)
                    self.cloud_versions[key]=filename
                records[name]={'file':filename,'observed_step':cloud['observed_step'],'camera':cloud['camera']}
            record={**VIEW,'clouds':records}
            signature=json.dumps({k:v for k,v in record.items() if k!='step'},sort_keys=True)
            if signature!=self.last_plan:
                with (self.root/'trace/planner_events.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                self.last_plan=signature
            camera=observation.cameras['agentview']
            cameras={'agentview':camera}
            if os.environ.get('CAP_SAVE_PLANNING_VIDEO','0')=='1':
                cameras['agentview_planning']=SimpleNamespace(rgb=render(camera))
            return original._encode_video_frame(self,SimpleNamespace(cameras=cameras),step)
        def finalize(self,**kwargs):
            try:
                if not self.finalized and getattr(self,'last_observation',None) is not None:
                    self._encode_video_frame(self.last_observation,VIEW['step'])
                return original.finalize(self,**kwargs)
            finally:
                sys.setprofile(None);audit_write()
    runner.RunRecorder=Recorder
