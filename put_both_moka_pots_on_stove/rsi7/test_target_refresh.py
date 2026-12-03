"""Focused live-target tests with synthetic public observations, no simulator."""
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

from cap_harness.contracts import Pose
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor, _ProgramValidator

BASE = Path(__file__).resolve().parent
source = (BASE/'RSI7.py').read_text()
tree = ast.parse(source)
_ProgramValidator().visit(tree)
defs = '\n'.join(ast.get_source_segment(source,n) for n in tree.body
                 if isinstance(n,(ast.Import,ast.FunctionDef)))
Q = [math.sqrt(0.5),0.0,math.sqrt(0.5),0.0]


def pot_at(x):
    points = [[x+i*0.005,j*0.005,k*0.01] for i in range(-2,3)
              for j in range(-2,3) for k in range(11)]
    return {'center':[x,0.0,0.05],'box':[[x-0.015,x+0.015],[-0.015,0.015],[0.0,0.1]],
            'points':points,'image_box':[x*100,0.0,x*100+40.0,40.0],
            'role':'target','confidence':1.0}


class Fixture:
    def __init__(self, shift_tick=5, hidden=False, position=0.0, native=False):
        self.ticks = 0
        self.shift_tick = shift_tick
        self.hidden = hidden
        self.position = [position,0.0,0.05]
        self.closed = []
        self.observations = []
        self.native = native

    def state(self):
        return NS(end_effector_poses={'primary':Pose(self.position,Q,'robot_base')},
                  joint_positions={'primary':self.position+Q},
                  gripper_positions={'primary':1.0})

    def ik(self, pose, seed_joints):
        return NS(ok=True,joint_positions=list(pose.position)+list(pose.quaternion_wxyz))

    def observe(self):
        self.observations.append(self.ticks)
        if self.hidden and self.ticks>=self.shift_tick:return []
        return [pot_at(0.05 if self.ticks>=self.shift_tick else 0.03)]

    def step(self, action):
        command = action.arms['primary']
        self.ticks += 1
        for axis in range(3):
            delta = float(command.target[axis])-self.position[axis]
            self.position[axis] += max(-0.001,min(0.001,delta))
        if command.gripper_position==0.0:self.closed.append(list(self.position))
        return NS(ok=True,terminated=self.native and self.ticks==7,truncated=False)


class Executor(ProgramExecutor):
    def __init__(self, fixture):
        super().__init__(ToolRegistry())
        self.fixture = fixture

    def public_namespace(self):
        return {'get_robot_state':self.fixture.state,'solve_ik':self.fixture.ik,
                'step':self.fixture.step,'observe_pots':self.fixture.observe,
                'original_pot':lambda:pot_at(0.03)}


header = '''
TOTAL_ACTION_BUDGET = 2000
MOTION_PROGRESS_WINDOW = 80
MOTION_PROGRESS_EPSILON_M = 0.001
TARGET_REFRESH_STEPS = 10
frame,embodiment = 'robot_base','libero'
control = {'ticks':0,'stopped':False,'gripper':1.0,'native_stop':None}
result = {'motions':[]}
'''
setup = '''
def detect(prompts,role):
    return observe_pots()
pot = original_pot()
grasp = {'pose':Pose([0.03,0.0,0.05],[0.7071067811865476,0.0,0.7071067811865476,0.0],frame),
    'pose_origin':'PUBLIC_EEF','source':'geometric_body_skill','width_m':0.08,
    'contact_point':[0.03,0.0,0.05],'provider_score':None}
attempt = {'grasp':{'public_eef_position':[0.03,0.0,0.05],'pose_origin':'PUBLIC_EEF'}}
tracking = grasp_tracking_context(grasp,pot,[],attempt)
'''
approach = '''
arrived = move([0.03,0.0,0.05],[0.7071067811865476,0.0,0.7071067811865476,0.0],
    gentle=True,phase='body_contact',tolerance=0.004,alignment_threshold=0.9998,tracking=tracking)
result['arrived'] = arrived
result['at_arrival_tick'] = control['ticks']
result['updated_pot_center'] = list(pot['center'])
result['updated_target'] = list(grasp_public_eef_pose(grasp).position)
result['updates'] = attempt.get('target_updates',[])
if arrived:
    grip(False)
'''


def execute(fixture, snippet=approach, custom_setup=setup):
    out = Executor(fixture).execute_program(header+defs+custom_setup+snippet)
    assert out.ok, out.error
    return out.result


checks = {}
for name,fixture in [
    ('shift_during_approach',Fixture(shift_tick=5)),
    ('shift_immediately_before_old_arrival',Fixture(shift_tick=25)),
    ('old_target_already_reached_but_object_moved',Fixture(shift_tick=0,position=0.03)),
]:
    result = execute(fixture)
    assert result['arrived'] and abs(result['updated_target'][0]-0.05)<1e-9
    assert fixture.closed and abs(fixture.closed[0][0]-0.05)<=0.004000001
    assert result['at_arrival_tick'] in fixture.observations
    checks[name] = {'arrival_tick':result['at_arrival_tick'],
        'updated_target':list(result['updated_target']),
        'first_close_position':fixture.closed[0],'fresh_observation_before_arrival':True}

fixture = Fixture(shift_tick=5,hidden=True)
result = execute(fixture)
assert not result['arrived'] and not fixture.closed
assert result['motions'][-1]['reason']=='live_target_not_visible_or_identity_unresolved'
checks['lost_visual_target_never_closes_against_stale_goal'] = {'ticks':fixture.ticks,'closed':False}

fixture = Fixture(shift_tick=0)
custom = setup+'''
grasp['pose'] = Pose([-0.07,0.0,0.05],[0.7071067811865476,0.0,0.7071067811865476,0.0],frame)
grasp['pose_origin'] = 'CGN_HAND_BASE'
tracking = grasp_tracking_context(grasp,pot,[],attempt)
'''
result = execute(fixture,custom_setup=custom)
assert result['arrived'] and abs(result['updated_target'][0]-0.05)<1e-9
checks['CGN_update_does_not_repeat_10cm_translation'] = {'updated_target':list(result['updated_target'])}

fixture = Fixture(shift_tick=100,native=True)
result = execute(fixture)
assert fixture.ticks==7 and not result['arrived'] and not fixture.closed
checks['native_termination_still_stops_immediately'] = {'ticks':7}

summary = {'status':'passed','policy_sha256':hashlib.sha256((BASE/'RSI7.py').read_bytes()).hexdigest(),
    'scope':'Only live visual target refresh, threshold order and target-loss handling. Real restricted executor with synthetic RGBD-derived body points and mocked IK/physics; no formal simulation.',
    'checks':checks,'formal_episodes_started':0}
(BASE/'target_refresh_validation.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
