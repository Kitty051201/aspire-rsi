"""Robot-only synthetic static XML and mock planner; no simulator steps/services."""
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch
import json
import numpy as np
import mujoco
from cap_harness.api import CapApi
from cap_harness.contracts import RobotState, Pose, PlanResult, Trajectory
from rsi22_2_runtime import FullArmApi
from held_geometry import StaticEE, HeldEnvelope, segment_hits_box, transform

# No scene objects or live data exist in this model. Only isolated FK runs.
xml='<mujoco><worldbody><body name="robot0_base" pos="2 3 4">'
for i in range(7):
    xml+=f'<body pos=".1 0 0"><joint name="robot0_joint{i+1}" axis="0 0 1"/><geom type="sphere" size=".01" mass=".01"/>'
xml+='<body name="gripper0_eef" pos=".1 0 0"/></body>'*0
xml+='<body name="gripper0_eef" pos=".1 0 0"/>'+('</body>'*7)+'</body></worldbody></mujoco>'
model=mujoco.MjModel.from_xml_string(xml)
adapter=N(native_env=N(sim=N(model=model))) # intentionally no live simulator data
predictor=StaticEE(adapter)
q0=np.zeros(7);q0[0]=-np.pi/2
q1=q0.copy();q1[0]=np.pi/2
raw=predictor.raw(q0)
# Public gripper convention differs from static body by a translation and yaw.
correction=np.eye(4);correction[:3,3]=[.02,-.01,.03]
public=raw@correction
quat=np.empty(4);mujoco.mju_mat2Quat(quat,public[:3,:3].flatten())
pose=Pose(public[:3,3],quat,'robot_base')
predictor.calibrate(q0,pose)
assert np.allclose(predictor.pose(q0),transform(pose))
offset=np.array([.035,-.02,.01])
center=public[:3,3]+public[:3,:3]@offset
box=np.array([center-.01,center+.01]).T
held=HeldEnvelope(box,pose)
assert np.allclose(held.offset,offset)
assert np.allclose(held.center(predictor.pose(q0)),center)
mid=held.center(predictor.pose(np.zeros(7)))
obstacle={'kind':'tall_bottle','box':np.array([mid-.015,mid+.015]).T}
start,end=[held.center(predictor.pose(q)) for q in [q0,q1]]
assert not segment_hits_box(start,end,obstacle['box'],held.radius)
curved=held.screen([q0,q1],predictor,[obstacle])
assert not curved['clear'] and curved['samples']>2
clear=held.screen([q0,q1],predictor,[{'kind':'white_box','box':[[5,6],[5,6],[5,6]]}])
assert clear['clear']

# Real runtime lifecycle and planner rejection, with mocked cuRobo return only.
state=RobotState(q0,np.zeros(7),pose,0.,'robot_base',embodiment='libero')
api=FullArmApi.__new__(FullArmApi);api._adapter=adapter;api.get_robot_state=lambda:state
api.configure_protected_obstacles([{'kind':'tall_bottle','box':obstacle['box']},
                                 {'kind':'white_box','box':[[5,6],[5,6],[5,6]]}])
attached=api.configure_held_object(box)
assert attached['attached']
trajectory=Trajectory(np.array([q0,q1]),.05,state.joint_names['primary'],
                      'mock_curobo',True,state,embodiment='libero')
with patch.object(CapApi,'plan_motion',return_value=PlanResult(True,trajectory=trajectory)):
    rejected=api.plan_motion(pose)
    assert not rejected.ok and rejected.error.details['status']=='held_swept_envelope_collision'
    assert not api.predict_held_motion(q1)['clear']
    api.configure_held_object(None)
    assert api.plan_motion(pose).ok and api.predict_held_motion(q1)['clear']
    api.configure_held_object(box)
    assert not api.plan_motion(pose).ok
print(json.dumps({'held_mock':'passed','checks':['static_FK_public_frame_calibration',
    'public_center_offset','curved_joint_path_hit_straight_endpoint_chord_misses',
    'clear_curve_accepted','runtime_plan_and_measured_command_rejection',
    'clear_on_release_and_reattach'],'simulation_steps':0,'services_started':False}))
