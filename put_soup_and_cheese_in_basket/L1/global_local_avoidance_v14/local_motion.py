"""Short-window RGB-D motion fit. Units: metres and control steps.

No scene constants, official motion parameters or persistent orbit are used.
The local osculating arc is recomputed from smoothed velocity/acceleration.
"""
import numpy as np

BASE_MARGIN_M = .020


def measured_history(history, tick):
    unique={}
    for h in history:
        if not h.get('measurement',True):continue
        t=float(h['observed_step']);p=np.asarray(h['center'],dtype=float)
        if t<=tick and p.shape==(3,) and np.isfinite(p).all():unique[t]=p
    times=np.array(sorted(unique))
    if len(times)==0:return times,np.empty((0,3))
    times=times[times>=times[-1]-25][-6:]
    # Long missing periods are not one continuous local fit.
    gaps=np.flatnonzero(np.diff(times)>10)
    if len(gaps):times=times[gaps[-1]+1:]
    return times,np.array([unique[t] for t in times])


def fit_local(times, positions):
    times,positions=times[-5:],positions[-5:]
    n=len(times)
    if n==0:raise ValueError('No measured trajectory')
    span=max(1.,float(times[-1]-times[0]));t=(times-times[-1])/span
    degree=min(3,max(0,n-2)) if n>=3 else n-1
    design=np.column_stack([t**i for i in range(degree+1)])
    base=np.exp(t*1.2);weights=base.copy()
    coefficients=None
    for _ in range(4):
        matrix=design*np.sqrt(weights[:,None]);rhs=positions*np.sqrt(weights[:,None])
        coefficients=np.linalg.lstsq(matrix,rhs,rcond=None)[0]
        residual=positions-design@coefficients
        distances=np.linalg.norm(residual,axis=1)
        scale=max(.0015,float(np.median(distances))*1.4826)
        weights=base*np.minimum(1.,2.5*scale/np.maximum(distances,1e-12))
    velocity=coefficients[1]/span if degree>=1 else np.zeros(3)
    acceleration=2*coefficients[2]/span**2 if degree>=2 else np.zeros(3)
    speed=float(np.linalg.norm(velocity));axis_rms=np.sqrt(np.average(residual**2,axis=0,weights=weights))
    tangent=velocity/max(speed,1e-12)
    tangential_acceleration=float(acceleration@tangent)
    normal_acceleration=acceleration-tangential_acceleration*tangent
    bend=float(np.linalg.norm(normal_acceleration))
    radius=speed**2/max(bend,1e-12)
    # Require resolved curvature over the observed window, not division by noise.
    resolved=bend*span**2>max(.004,4*float(np.linalg.norm(axis_rms)))
    curve=bool(n>=5 and np.linalg.norm(np.ptp(positions,axis=0))>.020 and speed*span>max(.020,6*float(np.linalg.norm(axis_rms))) and resolved and radius>.005 and
               float(np.linalg.norm(axis_rms))<max(.006,.06*float(np.linalg.norm(np.ptp(positions,axis=0)))))
    if not curve:
        # Recency-weighted line has stable derivatives when curvature is unresolved.
        if n<5:
            tt=t[-2:];pp=positions[-2:];ww=base[-2:]
        else:tt,pp,ww=t,positions,base
        line=np.column_stack([np.ones(len(tt)),tt]);c=np.linalg.lstsq(line*np.sqrt(ww[:,None]),pp*np.sqrt(ww[:,None]),rcond=None)[0]
        velocity=c[1]/span;speed=float(np.linalg.norm(velocity));tangent=velocity/max(speed,1e-12)
        coefficients[0]=c[0]
        axis_rms=np.sqrt(np.average((pp-line@c)**2,axis=0,weights=ww))
    return {'origin':coefficients[0], 'velocity':velocity,'acceleration':acceleration,
        'speed':speed,'tangent':tangent,'normal':normal_acceleration/max(bend,1e-12),
        'radius':radius if curve else None,'curve':curve,'axis_rms':axis_rms,
        'span':span,'last_step':float(times[-1]),'observations':n,
        'anchor_residual':np.abs(coefficients[0]-positions[-1])}


def extrapolate(model, offsets):
    offsets=np.asarray(offsets,dtype=float).reshape(-1)
    if not model['curve']:return model['origin']+offsets[:,None]*model['velocity']
    theta=offsets*model['speed']/model['radius']
    return model['origin']+model['radius']*(np.sin(theta)[:,None]*model['tangent']+
        (1-np.cos(theta))[:,None]*model['normal'])


def predict(history,tick,horizon=5):
    times,positions=measured_history(history,tick)
    if not len(times):raise ValueError('No real RGB-D history for motion prediction')
    model=fit_local(times,positions);age=max(0.,tick-times[-1])
    if age>10:raise ValueError('Measured trajectory is too old')
    offsets=age+np.arange(horizon+1,dtype=float)
    centers=extrapolate(model,offsets)
    # Empirical, causal forecast residual: predict the latest already-observed point
    # from the preceding history. No future points or simulator state are read.
    real={float(h['observed_step']):h for h in history if h.get('measurement',True) and h['observed_step']<=tick}
    past=[real[t] for t in sorted(real)][-8:];rates=[]
    for i in range(2,len(past)):
        end=float(past[i]['observed_step']);tt,pp=measured_history(past[:i],end)
        if len(tt)<2:continue
        interval=end-tt[-1]
        if not 0<interval<=10:continue
        previous=fit_local(tt,pp)
        error=np.abs(extrapolate(previous,[interval])[0]-np.asarray(past[i]['center']))
        rates.append(error/interval)
    rate_error=np.quantile(rates[-4:],.9,axis=0) if rates else np.full(3,.002)
    fit_error=2*model['axis_rms']+model['anchor_residual']
    margins=BASE_MARGIN_M+fit_error[None,:]*(1+offsets[:,None]/model['span'])+rate_error[None,:]*offsets[:,None]
    details={'model':'smoothed_local_curvature' if model['curve'] else 'smoothed_local_linear',
        'fit_observations':model['observations'],'fit_span_controls':model['span'],
        'last_measured_step':model['last_step'],'age_steps':age,
        'velocity_m_per_control':model['velocity'].tolist(),
        'acceleration_m_per_control2':model['acceleration'].tolist(),
        'curvature_radius_m':model['radius'],'fit_rms_per_axis_m':model['axis_rms'].tolist(),
        'causal_prediction_error_rate_m_per_control':rate_error.tolist(),'causal_validation_samples':len(rates),'base_padding_m':BASE_MARGIN_M,
        'forecast_centers':centers.tolist(),'sample_padding_m':margins.tolist(),
        'horizon_controls':horizon,'official_motion_parameters_used':False,
        'uncertainty_type':'empirical_fit_and_past_prediction_residual_not_formal_bound'}
    return centers,margins,details


def forecast_boxes(history,box,tick,horizon):
    centers,margins,details=predict(history,tick,horizon)
    half=np.diff(np.asarray(box,dtype=float),axis=1).ravel()/2
    boxes=[]
    for i,c in enumerate(centers):
        extent=half+margins[i]
        boxes.append(np.column_stack((c-extent,c+extent)))
        if i:
            # Cover the continuous sub-step arc between sample centres as well.
            deviation=0.
            radius=details['curvature_radius_m']
            if radius is not None:
                angle=np.linalg.norm(details['velocity_m_per_control'])/radius
                deviation=radius*(1-np.cos(min(abs(angle),np.pi)/2))
            extent=half+np.maximum(margins[i-1],margins[i])+deviation
            boxes.append(np.column_stack((np.minimum(centers[i-1],c)-extent,np.maximum(centers[i-1],c)+extent)))
    return boxes,details
