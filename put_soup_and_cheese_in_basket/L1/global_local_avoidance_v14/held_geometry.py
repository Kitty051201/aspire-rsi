"""Public held sphere swept along isolated robot FK, never native object poses.

Static-model access follows RSI22.1 RobotPredictor; this module reads only robot
joint addresses/base/EEF frames and writes its own MjData. It never copies live data.
"""
import numpy as np


def rotation(quaternion):
    w,x,y,z = np.asarray(quaternion,dtype=float)
    norm = np.linalg.norm([w,x,y,z])
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError('Invalid public EE quaternion')
    w,x,y,z = np.array([w,x,y,z])/norm
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def transform(pose):
    result = np.eye(4)
    result[:3,:3] = rotation(pose.quaternion_wxyz)
    result[:3,3] = pose.position
    return result


def segment_hits_box(start, end, box, radius):
    """Conservative swept-sphere screen using radius-expanded observed AABB."""
    low, high = np.asarray(box)[:,0]-radius, np.asarray(box)[:,1]+radius
    start,end = np.asarray(start),np.asarray(end)
    lower,upper = 0.,1.
    for axis in range(3):
        delta = end[axis]-start[axis]
        if abs(delta)<1e-12:
            if start[axis]<low[axis] or start[axis]>high[axis]:
                return False
        else:
            enter,leave = sorted([(low[axis]-start[axis])/delta,(high[axis]-start[axis])/delta])
            lower,upper = max(lower,enter),min(upper,leave)
            if lower>upper:
                return False
    return True


class StaticEE:
    def __init__(self, adapter):
        import mujoco
        self.mj = mujoco
        wrapped = adapter.native_env.sim.model
        self.model = getattr(wrapped,'_model',wrapped)
        if not isinstance(self.model,mujoco.MjModel):
            raise ValueError('Expected static robot MuJoCo model')
        self.data = mujoco.MjData(self.model) # isolated default state, no live-data copy
        self.arm = [int(self.model.jnt_qposadr[i]) for i in range(self.model.njnt)
                    if (mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_JOINT,i) or '').startswith('robot0_joint')]
        self.base = mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'robot0_base')
        self.eef = mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,'gripper0_eef')
        if len(self.arm)!=7 or min(self.base,self.eef)<0:
            raise ValueError('Unsupported static robot frame layout')
        self.correction = np.eye(4)

    def raw(self,joints):
        joints=np.asarray(joints,dtype=float)
        if joints.shape!=(7,) or not np.isfinite(joints).all():
            raise ValueError('Expected seven finite public robot joints')
        self.data.qpos[self.arm]=joints
        self.mj.mj_kinematics(self.model,self.data)
        br=self.data.xmat[self.base].reshape(3,3)
        result=np.eye(4)
        result[:3,:3]=br.T@self.data.xmat[self.eef].reshape(3,3)
        result[:3,3]=br.T@(self.data.xpos[self.eef]-self.data.xpos[self.base])
        return result

    def calibrate(self,joints,public_pose):
        # Robot-frame convention is calibrated exclusively against public EE pose.
        self.correction=np.linalg.inv(self.raw(joints))@transform(public_pose)

    def pose(self,joints):
        return self.raw(joints)@self.correction


class HeldEnvelope:
    """Observed box attached to the public end-effector pose; swept through robot FK."""
    def __init__(self,box,public_pose):
        import itertools
        box=np.asarray(box,dtype=float)
        if box.shape!=(3,2) or not np.isfinite(box).all() or np.any(box[:,1]<=box[:,0]):
            raise ValueError('Invalid public held RGB-D box')
        r=rotation(public_pose.quaternion_wxyz);position=np.asarray(public_pose.position)
        corners=np.array(list(itertools.product(*box)))
        self.local_corners=(corners-position)@r
        self.offset=r.T@(box.mean(axis=1)-position)
        self.geometry_radius=float(np.linalg.norm(np.ptp(box,axis=1)/2))
        self.margin=.010+.012+.005
        self.radius=self.geometry_radius+self.margin  # enclosing diagnostic only

    def center(self,pose):return pose[:3,3]+pose[:3,:3]@self.offset

    def corners(self,pose):return self.local_corners@pose[:3,:3].T+pose[:3,3]

    def display_box(self,pose):
        c=self.corners(pose)
        return np.column_stack((c.min(axis=0)-self.margin,c.max(axis=0)+self.margin))

    def screen(self,trajectory,predictor,boxes):
        q=np.asarray(trajectory,dtype=float)
        if q.ndim!=2 or q.shape[1]!=7 or len(q)<1 or not np.isfinite(q).all():
            raise ValueError('Invalid held-screen trajectory')
        previous=self.corners(predictor.pose(q[0]));samples=0
        for segment in range(max(1,len(q)-1)):
            start,end=q[segment],q[min(segment+1,len(q)-1)]
            count=max(1,int(np.ceil(np.max(np.abs(end-start))/.01)))
            for part in range(count+1):
                corners=self.corners(predictor.pose(start+(end-start)*part/count));samples+=1
                swept=np.concatenate((previous,corners))
                low=swept.min(axis=0)-self.margin;high=swept.max(axis=0)+self.margin
                for item in boxes:
                    obstacle=np.asarray(item['box'])
                    if np.all(high>=obstacle[:,0]) and np.all(low<=obstacle[:,1]):
                        return {'clear':False,'status':'held_swept_envelope_collision',
                            'screen_model':'pose_transformed_RGBD_box','padding_m':self.margin,
                            'held_swept_box':np.column_stack((low,high)).tolist(),
                            'protected_box':obstacle.tolist(),'protected_kind':item['kind'],
                            'segment':segment,'samples':samples,'observed_violation':False}
                previous=corners
        return {'clear':True,'status':'held_swept_envelope_clear','screen_model':'pose_transformed_RGBD_box',
                'padding_m':self.margin,'samples':samples,'observed_violation':False}
