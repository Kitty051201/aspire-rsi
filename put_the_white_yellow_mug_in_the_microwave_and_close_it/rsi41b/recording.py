"""Exactly two videos: raw external RGB, plus policy-only RGB-free planning view.

The planning renderer NEVER reads camera.rgb/depth to invent scene points.
Its geometry comes only from the executing policy's accepted observations and
its actual planner state. Observation age, candidates and approved routes are
explicitly distinguished. The raw camera is forwarded unchanged.
"""
import inspect
import itertools
import json
from contextlib import contextmanager
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import HalfspaceIntersection,ConvexHull
from functools import lru_cache

VIEW=768
WIDTH=1088
PALETTE={'cup':(255,208,65),'appliance':(120,165,205),'interior':(150,195,230),
         'protected_soap':(75,225,145),'protected_box':(65,215,230),'door':(193,145,250)}


def policy_context():
    frame=inspect.currentframe()
    try:
        while frame:
            namespace=frame.f_globals
            if 'control' in namespace and 'result' in namespace and 'strict_columns' in namespace:
                return namespace
            frame=frame.f_back
    finally:
        del frame
    return None


def project(camera,points):
    points=np.asarray(points,dtype=float).reshape(-1,3)
    matrix=np.asarray(camera.camera_pose.as_matrix())
    local=(points-matrix[:3,3])@matrix[:3,:3]
    good=np.isfinite(local).all(axis=1)&(local[:,2]>.02)
    k=np.asarray(camera.intrinsics)
    z=np.where(good,local[:,2],1.)
    xy=np.column_stack((k[0,0]*local[:,0]/z+k[0,2],k[1,1]*local[:,1]/z+k[1,2]))
    # External camera is512x512; use intrinsic principal point to avoid RGB access.
    scale=VIEW/max(2.*float(k[0,2]),1.)
    return np.rint(np.clip(xy*scale,-100000,100000)).astype(np.int32),good


def line3d(image,camera,points,color,width=2,dashed=False):
    if len(points)<2:return
    pixels,valid=project(camera,points)
    for i in range(len(pixels)-1):
        if not valid[i:i+2].all():continue
        a,b=pixels[i],pixels[i+1]
        if not dashed:
            cv2.line(image,tuple(a),tuple(b),color,width,cv2.LINE_AA)
        else:
            length=float(np.linalg.norm(b-a));count=max(1,int(length/10))
            for j in range(0,count,2):
                first=a+(b-a)*j/count;last=a+(b-a)*min(j+1,count)/count
                cv2.line(image,tuple(np.rint(first).astype(int)),tuple(np.rint(last).astype(int)),color,width,cv2.LINE_AA)


def column_vertices(column):
    points=np.array(list(itertools.product(*column['xy'],(0.,max(0.,column['ceiling'])))),dtype=float)
    if 'axes' in column:
        original=points.copy()
        for i in range(2):points[:,i]=column['origin'][i]+original[:,0]*column['axes'][0][i]+original[:,1]*column['axes'][1][i]
    return points


@lru_cache(maxsize=64)
def forbidden_edges(encoded):
    polytopes=json.loads(encoded);edges=[]
    for poly in polytopes:
        planes=[]
        for slab in poly['slabs']:
            axis=np.asarray(slab['axis'])
            planes.append(np.r_[axis,-slab['high']]);planes.append(np.r_[-axis,slab['low']])
        hull_points=HalfspaceIntersection(np.asarray(planes),np.asarray(poly['interior_point'])).intersections
        hull=ConvexHull(hull_points)
        unique=set()
        for face in hull.simplices:
            for a,b in [(face[0],face[1]),(face[1],face[2]),(face[0],face[2])]:unique.add(tuple(sorted((int(a),int(b)))))
        edges.extend([(hull_points[a].tolist(),hull_points[b].tolist()) for a,b in unique])
    return edges


def draw_column(image,camera,column):
    if 'polytopes' in column:
        color=(255,195,75) if column.get('role')=='observed_roof_routing_only' else ((200,135,255) if column.get('role')=='observed_door_routing_only' else (255,85,100))
        edges=forbidden_edges(json.dumps(column['polytopes'],sort_keys=True))
        for a,b in edges:line3d(image,camera,[a,b],color,1)
        return
    points=column_vertices(column)
    color=(255,195,75) if column.get('role')=='observed_roof_routing_only' else ((200,135,255) if column.get('role')=='observed_door_routing_only' else (255,85,100))
    for i in range(8):
        for bit in (1,2,4):
            j=i^bit
            if j>i:line3d(image,camera,points[[i,j]],color,1)


def render_planning(camera,snapshot,tcp,trail,step):
    image=np.full((VIEW,WIDTH,3),(14,21,32),dtype=np.uint8)
    canvas=image[:,:VIEW]
    cv2.rectangle(image,(VIEW,0),(WIDTH-1,VIEW-1),(24,33,48),-1)
    object_labels=[]
    for name,cloud in snapshot.get('recognized_clouds',{}).items():
        points=np.asarray(cloud['points']);stride=max(1,len(points)//3500)
        pixels,valid=project(camera,points[::stride])
        inside=valid&(pixels[:,0]>=0)&(pixels[:,0]<VIEW)&(pixels[:,1]>=0)&(pixels[:,1]<VIEW)
        xy=pixels[inside]
        canvas[xy[:,1],xy[:,0]]=PALETTE.get(name,(160,180,200))
        if len(xy):
            anchor=np.median(xy,axis=0).astype(int)
            observed=int(cloud['observed_step'])
            title=str(cloud.get('recognized_name',name))
            age=max(0,step-observed)
            object_labels.append((anchor,title+f' | obs {observed}; age {age}',PALETTE.get(name,(180,190,210))))
    for column in snapshot.get('planning_columns',[]):draw_column(canvas,camera,column)
    route=snapshot.get('planned_route',[])
    line3d(canvas,camera,route,(70,170,255),3,dashed=True)
    if len(route):
        pixels,valid=project(camera,route)
        for index,(point,good) in enumerate(zip(pixels,valid)):
            if good:
                cv2.circle(canvas,tuple(point),5,(70,170,255),-1,cv2.LINE_AA)
                cv2.putText(canvas,str(index),tuple(point+[7,-7]),cv2.FONT_HERSHEY_SIMPLEX,.45,(150,210,255),1,cv2.LINE_AA)
    for candidate in snapshot.get('candidate_targets',[]):
        point=candidate.get('point')
        if point is None:continue
        xy,good=project(camera,[point])
        if good[0]:cv2.drawMarker(canvas,tuple(xy[0]),(145,105,105),cv2.MARKER_TILTED_CROSS,7,1)
    target=snapshot.get('active_target')
    if target is not None:
        xy,good=project(camera,[target])
        if good[0]:
            point=xy[0]
            if 15<=point[0]<VIEW-15 and 75<=point[1]<VIEW-15:
                cv2.drawMarker(canvas,tuple(point),(90,255,195),cv2.MARKER_STAR,20,2)
            else:
                center=np.array([VIEW/2,VIEW/2]);direction=point-center
                ratios=[]
                for i,(lo,hi) in enumerate([(16,VIEW-16),(76,VIEW-16)]):
                    if direction[i]>0:ratios.append((hi-center[i])/direction[i])
                    elif direction[i]<0:ratios.append((lo-center[i])/direction[i])
                edge=center+min(ratios)*direction
                unit=direction/max(1.,np.linalg.norm(direction))
                cv2.arrowedLine(canvas,tuple(np.rint(edge-34*unit).astype(int)),tuple(np.rint(edge).astype(int)),(90,255,195),2,cv2.LINE_AA,tipLength=.35)
                text_x=max(8,min(VIEW-180,int(edge[0])+12))
                text_y=max(90,min(VIEW-18,int(edge[1])-12))
                cv2.putText(canvas,'target outside view',(text_x,text_y),cv2.FONT_HERSHEY_SIMPLEX,.45,(90,255,195),1,cv2.LINE_AA)
    if len(trail)>1:line3d(canvas,camera,trail,(255,185,65),1)
    xy,good=project(camera,[tcp])
    if good[0]:cv2.drawMarker(canvas,tuple(xy[0]),(245,245,245),cv2.MARKER_CROSS,14,2)
    # Names are the actual accepted text-segmentation labels. They can be
    # incorrect; do not replace them with hindsight or simulator object names.
    occupied=[]
    for anchor,title,color in object_labels:
        size=cv2.getTextSize(title,cv2.FONT_HERSHEY_SIMPLEX,.42,1)[0]
        x=max(8,min(VIEW-size[0]-8,int(anchor[0])+12))
        y=max(90,min(VIEW-14,int(anchor[1])-18))
        while any(abs(y-other)<21 for other in occupied) and y<VIEW-34:y+=23
        occupied.append(y)
        cv2.line(canvas,tuple(anchor),(x,y-4),color,1,cv2.LINE_AA)
        cv2.rectangle(canvas,(x-3,y-15),(min(VIEW-1,x+size[0]+3),y+4),(14,21,32),-1)
        cv2.putText(canvas,title,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
    cv2.rectangle(canvas,(0,0),(VIEW-1,64),(14,21,32),-1)
    cv2.putText(canvas,f'POLICY VIEW | step{step} | {snapshot.get("phase","observe")}',(10,24),cv2.FONT_HERSHEY_SIMPLEX,.52,(235,240,248),1,cv2.LINE_AA)
    cv2.putText(canvas,'No RGB background. Only accepted policy perception.',(10,48),cv2.FONT_HERSHEY_SIMPLEX,.47,(160,180,205),1,cv2.LINE_AA)
    x=VIEW+13
    labels=[('PLANNER STATE',(235,240,248)),(str(snapshot.get('route_status','NO PLAN YET')),(100,200,255)),
            ('Blue dashed: selected route',(100,190,255)),('Green star: active target',(90,255,195)),
            ('Orange: measured TCP trail',(255,185,65)),('Red: protected TCP exclusion',(255,100,110)),
            ('Purple: door routing exclusion',(200,150,255)),('Gold: observed roof routing only',(255,195,75)),
            ('3D TCP volumes; not object surfaces',(170,185,205)),('Points = last accepted observations',(205,215,230)),
            ('obs = observed step; age = steps',(160,180,205))]
    for i,(text,color) in enumerate(labels):cv2.putText(image,text,(x,28+25*i),cv2.FONT_HERSHEY_SIMPLEX,.40,color,1,cv2.LINE_AA)
    if target is not None:
        cv2.putText(image,'Target XYZ (robot base, m)',(x,305),cv2.FONT_HERSHEY_SIMPLEX,.43,(90,255,195),1,cv2.LINE_AA)
        cv2.putText(image,' '.join(f'{float(v):.3f}' for v in target),(x,325),cv2.FONT_HERSHEY_SIMPLEX,.48,(90,255,195),1,cv2.LINE_AA)
    y=360
    for name,cloud in snapshot.get('recognized_clouds',{}).items():
        observed=cloud['observed_step']
        cv2.putText(image,str(cloud.get('recognized_name',name)),(x,y),cv2.FONT_HERSHEY_SIMPLEX,.45,PALETTE.get(name,(180,180,180)),1,cv2.LINE_AA)
        cv2.putText(image,f'obs {observed}; age {step-observed}',(x,y+18),cv2.FONT_HERSHEY_SIMPLEX,.40,(170,190,210),1,cv2.LINE_AA)
        y+=47
    return image


def install_recording(runner):
    original=runner.RunRecorder

    class PolicyViewRecorder(original):
        def on_reset(self,observation,metadata):
            self.last_snapshot={};self.saved_clouds={};self.trail=[];self.last_signature=None
            self.policy_control=None;self.last_observation=None
            original.on_reset(self,observation,metadata)

        def _capture(self,step):
            namespace=policy_context()
            if namespace is not None:self.policy_control=namespace['control']
            if self.policy_control is not None:
                source=self.policy_control
                names=('phase','planning_columns','planned_route','route_status','active_target','candidate_targets','recognized_clouds','plan_version')
                self.last_snapshot={name:source[name] for name in names if name in source}
                self.last_snapshot['recognized_clouds']=dict(source.get('recognized_clouds',{}))
            snapshot=self.last_snapshot
            cloud_records={}
            for cloud in (self.policy_control or {}).get('cloud_history',[]):
                name=cloud['role'];version=cloud['version'];key=(name,version)
                filename=f'perception_{version:04d}_{name}.npz'
                if key not in self.saved_clouds:
                    np.savez_compressed(self.root/'trace'/filename,points=np.asarray(cloud['points']),
                                        observed_step=cloud['observed_step'],camera=cloud['camera'],role=name,recognized_name=cloud.get('recognized_name',name),score=cloud.get('score',0.))
                    self.saved_clouds[key]=filename
            for name,cloud in snapshot.get('recognized_clouds',{}).items():
                version=cloud['version'];key=(name,version)
                filename=f'perception_{version:04d}_{name}.npz'
                if key not in self.saved_clouds:
                    np.savez_compressed(self.root/'trace'/filename,points=np.asarray(cloud['points']),
                                        observed_step=cloud['observed_step'],camera=cloud['camera'],role=name,recognized_name=cloud.get('recognized_name',name),score=cloud.get('score',0.))
                    self.saved_clouds[key]=filename
                cloud_records[name]={'file':filename,'observed_step':cloud['observed_step'],'version':version,'recognized_name':cloud.get('recognized_name',name),'score':cloud.get('score',0.)}
            record={'step':step,'phase':snapshot.get('phase'),'route_status':snapshot.get('route_status'),
                    'route':snapshot.get('planned_route',[]),'active_target':snapshot.get('active_target'),
                    'candidate_targets':snapshot.get('candidate_targets',[]),'columns':snapshot.get('planning_columns',[]),
                    'clouds':cloud_records,'plan_version':snapshot.get('plan_version',0)}
            signature=json.dumps({k:v for k,v in record.items() if k!='step'},sort_keys=True)
            if signature!=self.last_signature:
                with (self.root/'trace/planner_events.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
                self.last_signature=signature
            return snapshot

        @contextmanager
        def span(self,*args,**kwargs):
            namespace=policy_context()
            if namespace is not None:self.policy_control=namespace['control']
            with original.span(self,*args,**kwargs) as active:
                yield active

        def _encode_video_frame(self,observation,step):
            self.last_observation=observation
            camera=observation.cameras['agentview']
            snapshot=self._capture(step)
            tcp=np.asarray(observation.robot_state.end_effector_poses['primary'].position,dtype=float)
            self.trail.append(tcp.tolist())
            planning=render_planning(camera,snapshot,tcp,self.trail[-600:],step)
            # Raw external RGB remains the original unmodified camera object.
            videos=SimpleNamespace(cameras={'agentview':camera,'agentview_planning':SimpleNamespace(rgb=planning)})
            return original._encode_video_frame(self,videos,step)

        def finalize(self,**kwargs):
            # A plan may be rejected after the last physics step. Preserve that
            # final belief state in both synchronized streams without moving.
            if not self.finalized and getattr(self,'last_observation',None) is not None:
                last_step=int((self.policy_control or {}).get('ticks',0))
                self._encode_video_frame(self.last_observation,last_step)
            return original.finalize(self,**kwargs)

    runner.RunRecorder=PolicyViewRecorder
