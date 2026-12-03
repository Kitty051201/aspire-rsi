import numpy as np


import cv2


def sphere_silhouette_support(center,radius,pixel_box,camera):
    """Check fitted 3-D sphere against its visible full contour using calibration.

    A small curved patch can fit a large sphere with tiny depth residual. Such a
    patch is not a fully observed ball. Partial silhouettes remain eligible for
    the existing history-guided RGB-D recovery, never for fresh reacquisition.
    """
    transform=np.asarray(camera.camera_pose.as_matrix(),dtype=float)
    x,y,z=(np.asarray(center,dtype=float)-transform[:3,3])@transform[:3,:3]
    k=np.asarray(camera.intrinsics,dtype=float);r=float(radius)
    if z<=r or r<=0:return {'supported':False,'reason':'invalid_projected_sphere'}
    denom=z*z-r*r
    expected=np.array([2*k[0,0]*r*np.sqrt(x*x+denom)/denom,
                       2*k[1,1]*r*np.sqrt(y*y+denom)/denom])
    observed=np.asarray(pixel_box[2:4],dtype=float)
    ratios=observed/expected
    return {'supported':bool(np.all(ratios>=.65) and np.all(ratios<=1.40)),
            'observed_diameter_px':observed.tolist(),'projected_sphere_diameter_px':expected.tolist(),
            'diameter_ratio':ratios.tolist(),'minimum_ratio':.65,'maximum_ratio':1.40,
            'source':'observed_RGBD_sphere_and_camera_calibration'}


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
            silhouette=sphere_silhouette_support(center,radius,[x,y,w,h],camera)
            valid=valid and silhouette['supported']
            diagnostics.append({'camera':name,'pixel_box':[x,y,w,h],'circularity':float(circularity),'dark_circularity':float(dark_circularity),'radius_from_depth':radius,'sphere_residual':residual,'fit_info':fit_info,'silhouette_support':silhouette,'rejection':None if valid else 'sphere_contour_depth_inconsistent','accepted':valid})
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
        if tick-history[-1]['observed_step']>10:
            accepted=reacquire_candidates(api,candidates,history,tick,diagnostics)
        candidates=accepted
        if not candidates:return {'ok':False,'reason':'no_temporally_consistent_sphere','diagnostics':diagnostics}
    external=[x for x in candidates if x['camera']=='agentview']
    pool=external or candidates
    if history:
        velocity,_,_=motion_statistics(history)
        age=max(0,tick-history[-1]['observed_step'])
        reference=np.asarray(history[-1]['center'])+velocity*min(age,5)
        chosen=min(pool,key=lambda x:np.linalg.norm(x['center']-reference)/max(x['radius'],1e-6)-.05*x['score'])
    else:chosen=max(pool,key=lambda x:x['score'])
    agrees=[x for x in candidates if np.linalg.norm(x['center']-chosen['center'])<max(x['radius'],chosen['radius'])]
    center=np.mean([x['center'] for x in agrees],axis=0)
    radius=max(x['radius']+np.linalg.norm(x['center']-center) for x in agrees)
    points=np.concatenate([x['points'] for x in agrees]);points=points[::max(1,len(points)//2500)]
    return {'ok':True,'points':points.tolist(),'cameras':[x['camera'] for x in agrees],
            'box':np.column_stack((center-radius,center+radius)).tolist(),'center':center.tolist(),
            'estimated_radius':float(radius),'diagnostics':diagnostics,'source':'RGB-D dark contour and sphere fitting'}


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


def motion_statistics(history):
    recent=history[-5:]
    positions=np.asarray([h['center'] for h in recent],dtype=float)
    times=np.asarray([h['observed_step'] for h in recent],dtype=float)
    velocity=np.zeros(3);speed=np.zeros(3);acceleration=np.zeros(3)
    if len(recent)>1:
        dt=np.maximum(np.diff(times),1)
        rates=np.diff(positions,axis=0)/dt[:,None]
        velocity=rates[-1]
        speed=np.quantile(np.abs(rates),.75,axis=0)
        if len(rates)>1:
            acceleration=np.quantile(np.abs(np.diff(rates,axis=0))/((dt[1:]+dt[:-1])/2)[:,None],.75,axis=0)
    return velocity,speed,acceleration

def association_rejection(candidate,history,tick):
    radius=float(np.median([h['estimated_radius'] for h in history]))
    if not .80*radius<candidate['radius']<1.25*radius:return 'radius_discontinuity'
    age=max(1,tick-history[-1]['observed_step'])
    if age>10:return 'track_reacquisition_required'
    delta=np.asarray(candidate['center'])-history[-1]['center']
    velocity,speed,acceleration=motion_statistics(history)
    # Each spatial direction has its own observed-motion envelope. Fast lateral
    # motion cannot authorize a sudden vertical identity switch.
    # Centre localization tolerance is independent of object diameter.
    base=.010
    if len(history)<2:
        if np.linalg.norm(delta)>base+.03*age:return 'bootstrap_position_jump'
        return None
    positions=np.asarray([h['center'] for h in history],dtype=float)
    allowed=base+(3 if len(history)<3 else 2)*speed*age+acceleration*age**2
    center=np.asarray(candidate['center'])
    if np.any(center<positions.min(axis=0)-allowed) or np.any(center>positions.max(axis=0)+allowed):
        return 'axis_displacement_outlier'
    if age<=10:
        innovation=delta-velocity*age
        bootstrap=3*speed*age if len(history)<3 else np.zeros(3)
        if np.any(np.abs(innovation)>base+bootstrap+2*acceleration*age**2):return 'velocity_innovation_outlier'
    return None


def reacquire_candidates(api,candidates,history,tick,diagnostics):
    """Confirm a new visible track over two measurements after a long gap.

    Use the camera that established this identity, learned radius and locally
    consistent motion. No off-screen prediction is promoted to measurement.
    """
    trusted=getattr(api,'_ball_identity_cameras',history[0].get('cameras',[]))
    radius=float(np.median([h['estimated_radius'] for h in history]))
    options=[c for c in candidates if c['camera'] in trusted and .8*radius<c['radius']<1.25*radius]
    previous=getattr(api,'_ball_pending_reacquisition',None)
    accepted=[]
    for candidate in options:
        if previous is not None and 0<tick-previous['observed_step']<=10:
            if association_rejection(candidate,[previous],tick) is None:
                accepted.append(candidate)
    if accepted:
        api._ball_reacquired_segment=previous
        api._ball_pending_reacquisition=None
        diagnostics.append({'reacquisition':'two_measured_observations_confirmed','step':tick})
        return accepted
    if options:
        chosen=max(options,key=lambda c:c['score'])
        api._ball_pending_reacquisition={'center':np.asarray(chosen['center']).tolist(),
            'estimated_radius':float(chosen['radius']),'observed_step':tick,'measurement':True,
            'cameras':[chosen['camera']]}
    elif previous is not None and tick-previous['observed_step']>10:
        api._ball_pending_reacquisition=None
    diagnostics.append({'reacquisition':'awaiting_second_measured_observation','step':tick})
    return []


def track_guided_recovery(api,history,tick):
    """Fit actual RGB-D pixels in a short-horizon track ROI, allowing a partial silhouette."""
    if len(history)<2:return None
    last=history[-1];age=tick-last['observed_step']
    if age<0 or age>10:return None
    from local_motion import predict
    centers,margins,_=predict(history,tick,0)
    center=centers[0]
    radius=float(np.median([h['estimated_radius'] for h in history]))
    extent=2*radius+margins[0]
    low,high=center-extent,center+extent
    import itertools
    corners=np.array(list(itertools.product(*zip(low,high))))
    obs=api.get_observation();options=[]
    for name in ['agentview','robot0_eye_in_hand']:
        camera=obs.cameras[name];rgb=np.asarray(camera.rgb)
        transform=np.asarray(camera.camera_pose.as_matrix());k=np.asarray(camera.intrinsics)
        local=(corners-transform[:3,3])@transform[:3,:3]
        if np.any(local[:,2]<=.01):continue
        xy=np.column_stack((k[0,0]*local[:,0]/local[:,2]+k[0,2],k[1,1]*local[:,1]/local[:,2]+k[1,2]))
        x0,y0=np.floor(xy.min(0)).astype(int);x1,y1=np.ceil(xy.max(0)).astype(int)
        x0,x1=max(0,x0),min(rgb.shape[1],x1+1);y0,y1=max(0,y0),min(rgb.shape[0],y1+1)
        if x1<=x0 or y1<=y0:continue
        mask=np.zeros(rgb.shape[:2],bool)
        mask[y0:y1,x0:x1]=np.max(rgb[y0:y1,x0:x1],axis=2)<90
        if mask.sum()<40:continue
        points=np.asarray(api.mask_to_point_cloud(mask,name,target_frame=obs.robot_state.base_frame).points)
        points=points[np.isfinite(points).all(1)]
        points=points[np.all((points>=low)&(points<=high),axis=1)]
        if len(points)<40:continue
        fitted=robust_sphere(points,radius)
        if fitted is None:continue
        c,r,residual,inliers,info=fitted
        candidate={'center':c,'radius':r}
        if association_rejection(candidate,history,tick) is not None:continue
        if np.linalg.norm(c-center)>np.linalg.norm(extent):continue
        observed=points[inliers]
        if np.min(np.ptp(observed,axis=0))<.003:continue
        options.append((residual,{'ok':True,'center':c.tolist(),'estimated_radius':r,
            'box':np.column_stack((c-r,c+r)).tolist(),'points':observed.tolist(),'cameras':[name],
            'source':'track_guided_actual_RGBD_sphere','diagnostics':[{'camera':name,'pixel_box':[x0,y0,x1-x0,y1-y0],'fit_info':info}]}))
    return min(options,key=lambda v:v[0])[1] if options else None

def detect(api):
    current=measure(api)
    tick=int(api.get_task_context().metadata.get('episode_steps_used',0))
    history=getattr(api,'_ball_visual_history',[])
    if not current['ok']:
        recovered=track_guided_recovery(api,history,tick)
        if recovered is not None:current=recovered
    if current['ok']:
        current.update(observed_step=tick,measurement=True)
        if not history:api._ball_identity_cameras=list(current['cameras'])
        segment=getattr(api,'_ball_reacquired_segment',None)
        if segment is not None:
            history=[segment]
            api._ball_reacquired_segment=None
        if not history or history[-1]['observed_step']!=tick:history.append(current)
        api._ball_visual_history=history[-8:]
        return current
    # Bridge at most two observation intervals; cached points keep their true timestamp.
    if len(history)<2:return current
    last=history[-1];age=tick-last['observed_step']
    if age<0 or age>10:return current
    from local_motion import predict
    centers,_,_=predict(history,tick,0)
    predicted=centers[0]
    radius=last['estimated_radius']
    return {'ok':True,'center':predicted.tolist(),'estimated_radius':radius,
        'box':np.column_stack((predicted-radius,predicted+radius)).tolist(),
        'points':last['points'],'cameras':last['cameras'],'observed_step':last['observed_step'],
        'measurement':False,'age_steps':age,'source':'local_motion_coast_cached_points',
        'diagnostics':current.get('diagnostics',[])}


def forecast_boxes(history,box,tick,horizon):
    from local_motion import forecast_boxes as local_forecast_boxes
    return local_forecast_boxes(history,box,tick,horizon)

