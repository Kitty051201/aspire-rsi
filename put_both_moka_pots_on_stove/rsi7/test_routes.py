"""Only route-height/recovery changes; no simulator or model service launch."""
import ast
import hashlib
import json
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
old_source = (BASE.parent/'rsi6/RSI6.py').read_text()
old_tree = ast.parse(old_source)
old_entry = next(n for n in old_tree.body if isinstance(n,ast.FunctionDef) and n.name=='side_entry_plan')
old_def = ast.get_source_segment(old_source,old_entry).replace('def side_entry_plan(', 'def old_side_entry_plan(',1)
record = json.loads((BASE.parent/'rsi6/series/RSI6/development/state_0/policy_report.json').read_text())['result']
attempt = record['objects'][0]['attempts'][0]
pot = attempt['selection']
protected = record['perception']['protected']
grasp = attempt['grasp']
initial = NS(end_effector_poses={'primary':Pose([0.45153535100881836,0.0,0.40],
                 [-6.994976358224933e-6,0.999596605802075,0.00024620194228314207,-0.028400088109810595], 'robot_base')},
             joint_positions={'primary':[0.0]*7})


class FixtureExecutor(ProgramExecutor):
    def public_namespace(self):
        return {'get_robot_state':lambda:initial,
                'solve_ik':lambda pose,seed_joints:NS(ok=True,joint_positions=[0.0]*7)}


header = '''
frame,embodiment = 'robot_base','libero'
TOTAL_ACTION_BUDGET = 2000
control = {'ticks':0,'stopped':False,'gripper':1.0,'native_stop':None}
result = {}
'''
fixture = '\npot = '+repr(pot)+'\nprotected = '+repr(protected)+'''
grasp = {'pose':Pose('''+repr(grasp['public_eef_position'])+','+repr(grasp['quaternion'])+''',frame),
         'source':'geometric_body_skill','pose_origin':'PUBLIC_EEF','width_m':0.08,
         'contact_point':''' + repr(grasp['public_eef_position'])+''','provider_score':None}
'''


def execute(snippet):
    out = FixtureExecutor(ToolRegistry()).execute_program(header+defs+'\n'+old_def+fixture+snippet)
    assert out.ok, out.error
    return out.result


out = execute('''
old = old_side_entry_plan(grasp,pot,protected,get_robot_state())
new = side_entry_plan(grasp,pot,protected,get_robot_state())
result = {'old_height':old['orientation_point'][2], 'new_height':new['orientation_point'][2],
          'new_length':new['path_length_m'],'rotation':new['rotation_clearance'],
          'route':new['transit']['route']+new['approach_route']}
''')
assert out['new_height'] < out['old_height']-0.10, out
reports = {'recorded_scene_geometry_mock_ik':dict(out)}

out = execute('''
first = side_entry_plan(grasp,pot,protected,get_robot_state())
far = {'box':[[10.0,10.1],[10.0,10.1],[0.0,100.0]],'role':'far_test_bottle'}
second = side_entry_plan(grasp,pot,protected+[far],get_robot_state())
result = {'first_height':first['orientation_point'][2],'second_height':second['orientation_point'][2],
          'first_length':first['path_length_m'],'second_length':second['path_length_m']}
''')
assert abs(out['first_height']-out['second_height'])<1e-9
assert abs(out['first_length']-out['second_length'])<1e-9
reports['far_100m_obstacle_does_not_raise_local_plan'] = dict(out)

out = execute('''
far_pot = {'box':[[5.0,5.1],[5.0,5.1],[0.0,0.1]],'role':'target'}
near = {'box':[[-0.01,0.01],[-0.01,0.01],[0.0,0.342]],'role':'bottle'}
p,audit = local_rotation_point([0.0,0.0,0.0],far_pot,[near],0.108,0.04)
result = {'height':p[2],'audit':audit}
''')
assert abs(out['height']-(0.342+0.108+0.045))<1e-9
reports['near_bottle_still_has_strict_rotation_clearance'] = dict(out)

out = execute('''
envelope = strict_envelope([[0.0,0.01],[0.0,0.01],[0.0,0.01]],[0.0,0.0],0.0)
routes = strict_routes([0.0,0.0,0.10],[0.15,0.10,0.20],[],envelope)
result = {'first_route':routes[0]}
''')
assert out['first_route']==((0.15,0.10,0.20),)
reports['clear_diagonal_is_direct'] = dict(out)

out = execute('''
envelope = strict_envelope([[0.0,0.01],[0.0,0.01],[0.0,0.01]],[0.0,0.0],0.0)
objects = [{'box':[[0.05,0.10],[-0.01,0.01],[0.0,0.20]],'role':'protected'}]
start,finish = [-0.1,0.0,0.1],[0.25,0.0,0.1]
routes = strict_routes(start,finish,objects,envelope)
path = [start]+routes[0]
columns = strict_columns(objects,envelope)
result = {'found':bool(routes),'clear':not any(segment_hits_column(path[i],path[i+1],o)
    for i in range(len(path)-1) for o in columns)}
''')
assert out['found'] and out['clear']
reports['blocked_direct_segment_still_detours'] = dict(out)

out = execute('''
def move(position,quaternion,gentle=False,phase='motion',tolerance=0.012):
    result.setdefault('targets',[]).append(list(position))
    return True
entry = {'pregrasp':[0.40,0.25,0.05],'orientation_point':[0.40,0.25,0.495]}
result['recovered'] = recover_grasp(grasp,entry,pot,[],{'closed':False})
''')
assert out['recovered'] and all(p[2]<0.495 for p in out['targets'])
reports['recovery_does_not_return_to_old_high_pose'] = dict(out)

def plain(value):
    from collections.abc import Mapping
    if isinstance(value,Mapping):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value

summary = {'status':'passed','policy_sha256':hashlib.sha256((BASE/'RSI7.py').read_bytes()).hexdigest(),
           'scope':'Route-height/recovery changes only. Restricted executor with saved public scene geometry, synthetic contact point and mock IK; no physical feasibility/success claim.',
           'checks':plain(reports),'formal_episodes_started':0}
(BASE/'validation.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
