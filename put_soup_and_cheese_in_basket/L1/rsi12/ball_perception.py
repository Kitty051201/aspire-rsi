"""Dark circular candidates plus measured-depth sphere fit; public RGB-D only."""
import numpy as np
import cv2

def measure(api):
    obs=api.get_observation();candidates=[];diagnostics=[]
    for name in ['agentview','robot0_eye_in_hand']:
        camera=obs.cameras[name];rgb=np.asarray(camera.rgb)
        mask=(np.max(rgb,axis=2)<55).astype(np.uint8)*255
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            dark_area=cv2.contourArea(contour);dark_perimeter=cv2.arcLength(contour,True)
            dark_circularity=4*np.pi*dark_area/max(dark_perimeter**2,1)
            contour=cv2.convexHull(contour)
            area=cv2.contourArea(contour);perimeter=cv2.arcLength(contour,True)
            if dark_area/max(area,1)<.55:continue
            x,y,w,h=cv2.boundingRect(contour)
            circularity=4*np.pi*area/max(perimeter*perimeter,1)
            if area<60 or area>rgb.shape[0]*rgb.shape[1]*.08 or not .78<w/max(h,1)<1.28 or circularity<.75:continue
            if x<2 or y<2 or x+w>=rgb.shape[1]-2 or y+h>=rgb.shape[0]-2:continue
            binary=np.zeros(mask.shape,np.uint8);cv2.drawContours(binary,[contour],-1,1,-1)
            # Remove hull boundary pixels before depth projection; number pixels inside remain valid.
            binary=cv2.erode(binary,np.ones((3,3),np.uint8))
            cloud=api.mask_to_point_cloud(binary.astype(bool),name,target_frame=obs.robot_state.base_frame)
            points=np.asarray(cloud.points);points=points[np.isfinite(points).all(axis=1)]
            if len(points)<40:continue
            history=getattr(api,'_ball_visual_history',[])
            learned_radius=float(np.median([h['estimated_radius'] for h in history])) if history else None
            fitted=robust_sphere(points,learned_radius)
            if fitted is None:
                diagnostics.append({'camera':name,'pixel_box':[x,y,w,h],'accepted':False,'rejection':'no_depth_consensus'})
                continue
            center,radius,residual,inliers,fit_info=fitted
            points=points[inliers]
            spans=np.quantile(points,.98,axis=0)-np.quantile(points,.02,axis=0)
            valid=bool(min(spans)>.003 and min(spans)/max(spans)>.18 and residual<.12*radius and radius<1.5*max(spans))
            diagnostics.append({'camera':name,'pixel_box':[x,y,w,h],'circularity':float(circularity),'dark_circularity':float(dark_circularity),'radius_from_depth':radius,'sphere_residual':residual,'fit_info':fit_info,'accepted':valid})
            if not valid:continue
            candidates.append({'center':center,'radius':radius,'points':points,'camera':name,'score':circularity-residual/max(radius,1e-6)})
    if not candidates:return {'ok':False,'reason':'no_depth_supported_dark_sphere','diagnostics':diagnostics}
    history=getattr(api,'_ball_visual_history',[])
    tick=int(api.get_task_context().metadata.get('episode_steps_used',0))
    if history:
        accepted=[]
        for candidate in candidates:
            reason=association_rejection(candidate,history,tick)
            diagnostics.append({'camera':candidate['camera'],'candidate_center':candidate['center'].tolist(),
                                'association_accepted':reason is None,'association_rejection':reason})
            if reason is None:accepted.append(candidate)
        candidates=accepted
        if not candidates:return {'ok':False,'reason':'no_temporally_consistent_sphere','diagnostics':diagnostics}
    external=[x for x in candidates if x['camera']=='agentview']
    chosen=max(external or candidates,key=lambda x:x['score'])
    agrees=[x for x in candidates if np.linalg.norm(x['center']-chosen['center'])<max(x['radius'],chosen['radius'])]
    center=np.mean([x['center'] for x in agrees],axis=0)
    radius=max(x['radius']+np.linalg.norm(x['center']-center) for x in agrees)
    points=np.concatenate([x['points'] for x in agrees]);points=points[::max(1,len(points)//2500)]
    return {'ok':True,'points':points.tolist(),'cameras':[x['camera'] for x in agrees],
            'box':np.column_stack((center-radius,center+radius)).tolist(),'center':center.tolist(),
            'estimated_radius':float(radius),'diagnostics':diagnostics,'source':'RGB-D dark contour and sphere fitting'}

def detect(api):
    tick=int(api.get_task_context().metadata.get('episode_steps_used',0))
    current=measure(api)
    history=getattr(api,'_ball_visual_history',[])
    if current['ok']:
        current.update(observed_step=tick,measurement=True)
        if not history or history[-1]['observed_step']!=tick:history.append(current)
        api._ball_visual_history=history[-8:]
        return current
    if len(history)<3:return current
    last=history[-1];age=tick-last['observed_step']
    if age<0 or age>learned_age_limit(history):return dict(current,reason='visual_track_expired',age_steps=age,age_limit=learned_age_limit(history))
    recent=history[-5:];p=np.asarray([h['center'][:2] for h in recent]);times=np.asarray([h['observed_step'] for h in recent])
    origin=np.mean(p,axis=0);q=p-origin
    fit=np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),np.sum(q*q,axis=1),rcond=None)[0]
    center=fit[:2]+origin;radius2=fit[2]+np.dot(fit[:2],fit[:2])
    if radius2<=0:return current
    radius=float(np.sqrt(radius2));residual=float(np.max(np.abs(np.linalg.norm(p-center,axis=1)-radius)))
    angles=np.arctan2(p[:,1]-center[1],p[:,0]-center[0])
    gaps=np.diff(times);short=gaps<=2*np.median(gaps)
    rates=np.arctan2(np.sin(np.diff(angles)),np.cos(np.diff(angles)))/np.maximum(gaps,1)
    rate=np.median(rates[short]);expected=angles[-1]+rate*(times-times[-1])
    angles=angles+2*np.pi*np.round((expected-angles)/(2*np.pi))
    velocity=float(np.linalg.lstsq(np.column_stack((times-times[-1],np.ones(len(times)))),angles,rcond=None)[0][0])
    if residual>.12*radius or abs(velocity)>.5 or radius>10*max(np.ptp(p,axis=0)):return dict(current,reason='visual_motion_fit_unreliable')
    angle=angles[-1]+velocity*age
    predicted=np.array([center[0]+radius*np.cos(angle),center[1]+radius*np.sin(angle),last['center'][2]])
    z=np.asarray([h['center'][2] for h in recent])
    z_speed=float(np.max(np.abs(np.diff(z))/np.maximum(np.diff(times),1)))
    extent=np.array([last['estimated_radius']+.002*age+residual]*2+
                    [last['estimated_radius']+.005+float(np.ptp(z))+z_speed*age])
    return {'ok':True,'center':predicted.tolist(),'box':np.column_stack((predicted-extent,predicted+extent)).tolist(),
            'points':last['points'],'cameras':last['cameras'],'estimated_radius':last['estimated_radius'],
            'measurement':False,'observed_step':last['observed_step'],'geometry_step':tick,'age_steps':age,
            'source':'short occlusion prediction fitted only to previous RGB-D centers; points remain cached',
            'learned_orbit_center':center.tolist(),'learned_orbit_radius':radius,'learned_radians_per_control':velocity,
            'fit_residual':residual,'prediction_age_limit':learned_age_limit(history),'diagnostics':current.get('diagnostics',[])}


def association_rejection(candidate,history,tick):
    # Every track parameter comes from previous accepted RGB-D measurements.
    r=float(np.median([x['estimated_radius'] for x in history]))
    if not .65*r<candidate['radius']<1.5*r:return 'radius_discontinuity'
    last=history[-1];age=max(1,tick-last['observed_step'])
    center=np.asarray(candidate['center']);previous=np.asarray(last['center'])
    if abs(center[2]-previous[2])>max(r,.015):return 'depth_height_discontinuity'
    speeds=[np.linalg.norm(np.asarray(b['center'])-a['center'])/max(1,b['observed_step']-a['observed_step'])
            for a,b in zip(history,history[1:])]
    allowance=3*r+(2*max(speeds) if speeds else .03)*age
    if np.linalg.norm(center-previous)>allowance:return 'position_jump'
    if len(history)>=5:
        xy=np.asarray([h['center'][:2] for h in history[-5:]]);origin=xy.mean(axis=0);q=xy-origin
        fit=np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),np.sum(q*q,axis=1),rcond=None)[0]
        radius2=fit[2]+np.dot(fit[:2],fit[:2])
        if radius2>0:
            orbit=fit[:2]+origin;radius=np.sqrt(radius2)
            error=np.max(np.abs(np.linalg.norm(xy-orbit,axis=1)-radius))
            if error<.12*radius and radius<10*max(np.ptp(xy,axis=0)):
                radial_error=abs(np.linalg.norm(center[:2]-orbit)-radius)
                if radial_error>2*r+2*error:return 'visual_orbit_discontinuity'
    return None


def forecast_boxes(history,box,tick,horizon):
    if len(history)<5:return None
    recent=history[-5:];p=np.asarray([h['center'] for h in recent]);times=np.asarray([h['observed_step'] for h in recent])
    origin=p[:,:2].mean(axis=0);q=p[:,:2]-origin
    fit=np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),np.sum(q*q,axis=1),rcond=None)[0]
    radius2=fit[2]+np.dot(fit[:2],fit[:2])
    if radius2<=0:return None
    orbit=fit[:2]+origin;radius=np.sqrt(radius2)
    if radius>10*max(np.ptp(q,axis=0)):return None
    angles=np.arctan2(p[:,1]-orbit[1],p[:,0]-orbit[0])
    gaps=np.diff(times);short=gaps<=2*np.median(gaps)
    rates=np.arctan2(np.sin(np.diff(angles)),np.cos(np.diff(angles)))/np.maximum(gaps,1)
    if not np.any(short):return None
    rate=np.median(rates[short])
    expected=angles[-1]+rate*(times-times[-1])
    unwrapped=angles+2*np.pi*np.round((expected-angles)/(2*np.pi))
    line=np.linalg.lstsq(np.column_stack((times-times[-1],np.ones(len(times)))),unwrapped,rcond=None)[0]
    if abs(line[0])>.5:return None
    fitted=orbit+radius*np.column_stack((np.cos((times-times[-1])*line[0]+line[1]),np.sin((times-times[-1])*line[0]+line[1])))
    error=float(np.max(np.linalg.norm(fitted-p[:,:2],axis=1)))
    ball_radius=float(np.median([h['estimated_radius'] for h in recent]))
    if error>ball_radius:return None
    age=tick-times[-1]
    if age<0 or age>learned_age_limit(history):return None
    margin=.020+2*error+.002*age
    # Half-step samples plus an interpolation bound cover the intervening arc.
    sampling_bound=radius*abs(line[0])*.25
    physical_radius=max(float(h['estimated_radius']) for h in recent)
    z_speed=float(np.max(np.abs(np.diff(p[:,2]))/np.maximum(np.diff(times),1)))
    z_margin=.010+float(np.ptp(p[:,2]))+z_speed*(age+horizon)
    extent=np.array([physical_radius+margin+sampling_bound]*2+[physical_radius+z_margin])
    boxes=[];centers=[]
    for dt in np.arange(0,horizon+.25,.5):
        angle=(tick+dt-times[-1])*line[0]+line[1]
        center=np.array([orbit[0]+radius*np.cos(angle),orbit[1]+radius*np.sin(angle),np.median(p[:,2])])
        boxes.append(np.column_stack((center-extent,center+extent)));centers.append(center.tolist())
    # Always include actual current measured occupancy with the same 20mm base margin.
    boxes.append(box+np.array([[-.020,.020]]*3))
    return boxes,{'model':'circle fitted from RGB-D history','fit_error_m':error,'age_steps':int(age),'prediction_age_limit':learned_age_limit(history),
                  'forecast_centers':centers,'margin_xy_m':margin,'margin_z_m':z_margin,'sample_gap_bound_m':sampling_bound,
                  'official_motion_parameters_used':False}


def robust_sphere(points,learned_radius=None):
    """Consensus over public depth points. Radius prior is learned from this episode."""
    points=np.asarray(points);origin=np.median(points,axis=0);p=points-origin
    span=np.quantile(p,.95,axis=0)-np.quantile(p,.05,axis=0)
    low=.65*learned_radius if learned_radius is not None else .15*max(span)
    high=1.5*learned_radius if learned_radius is not None else 1.5*max(span)
    threshold=max(.0015,.06*(learned_radius if learned_radius is not None else max(span)/2))
    def fit(sample):
        design=np.column_stack((2*sample,np.ones(len(sample))))
        coef,_,rank,_=np.linalg.lstsq(design,np.sum(sample*sample,axis=1),rcond=None)
        r2=coef[3]+np.dot(coef[:3],coef[:3])
        if rank<4 or r2<=0:return None
        radius=float(np.sqrt(r2))
        if not low<radius<high:return None
        return coef[:3],radius
    rng=np.random.default_rng(17);best=None;best_count=0
    proposals=[p]+[p[rng.choice(len(p),4,replace=False)] for _ in range(80)]
    for sample in proposals:
        proposal=fit(sample)
        if proposal is None:continue
        center,radius=proposal;errors=np.abs(np.linalg.norm(p-center,axis=1)-radius)
        inliers=errors<threshold;count=int(inliers.sum())
        if count>best_count:best=(center,radius,inliers);best_count=count
    if best is None or best_count<max(40,.55*len(p)):return None
    center,radius,inliers=best
    for _ in range(2):
        refined=fit(p[inliers])
        if refined is None:break
        c,r=refined;mask=np.abs(np.linalg.norm(p-c,axis=1)-r)<threshold
        if int(mask.sum())<best_count*.9:break
        center,radius,inliers=c,r,mask
    residual=float(np.median(np.abs(np.linalg.norm(p[inliers]-center,axis=1)-radius)))
    return center+origin,radius,residual,inliers,{'input_points':len(p),'inliers':int(inliers.sum()),
        'residual_threshold_m':threshold,'radius_prior_source':'accepted RGB-D history' if learned_radius else 'current RGB-D span'}


def learned_age_limit(history):
    """Permit at most one visually estimated cycle, capped at 80 controls."""
    if len(history)<5:return 30
    recent=history[-8:];p=np.asarray([h['center'][:2] for h in recent]);t=np.asarray([h['observed_step'] for h in recent])
    origin=p.mean(axis=0);q=p-origin
    fit=np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),np.sum(q*q,axis=1),rcond=None)[0]
    r2=fit[2]+np.dot(fit[:2],fit[:2])
    if r2<=0:return 30
    center=fit[:2]+origin;radius=np.sqrt(r2)
    error=float(np.max(np.abs(np.linalg.norm(p-center,axis=1)-radius)))
    if error>min(.01,.1*radius) or radius>10*max(np.ptp(p,axis=0)):return 30
    angles=np.arctan2(p[:,1]-center[1],p[:,0]-center[0]);gaps=np.diff(t)
    rates=np.arctan2(np.sin(np.diff(angles)),np.cos(np.diff(angles)))/np.maximum(gaps,1)
    rates=rates[gaps<=2*np.median(gaps)]
    if len(rates)<2:return 30
    rate=float(np.median(rates))
    if abs(rate)<.01 or abs(rate)>.5 or np.max(np.abs(rates-rate))>.25*abs(rate):return 30
    return max(30,min(80,int(np.ceil(2*np.pi/abs(rate)))))
