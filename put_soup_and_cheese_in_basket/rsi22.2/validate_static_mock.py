"""No simulator, provider, network, or service calls; exercise extracted policy code."""
from pathlib import Path
from types import SimpleNamespace as N
import ast
import math
import json

b = Path(__file__).resolve().parent
tree = ast.parse((b/'RSI22_2.py').read_text())
functions = ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)
                            and n.name in {'move','distance'}],type_ignores=[])

def exercise(goal, budget=1000, lag=.25, failures=0, tolerance=.012, invalid=False):
    q = [0.0]*7
    commands = []
    counter = [0]
    control = dict(stopped=False,total_ticks=0,ticks=0)
    report = {'motions':[]}
    def state():
        return N(joint_positions={'primary':q[:]},end_effector_poses={
            'primary':N(position=[q[0],0,0],quaternion_wxyz=[1,0,0,0])})
    def plan(pose,start_joints):
        counter[0]+=1
        if counter[0] <= failures:
            return N(ok=False,trajectory=None,error=N(code=N(value='no_result'),message='no_result',details={'start_state_feasible':True}))
        if invalid:
            rows=[[1]*7,[2]*7]
        else:
            rows=[[start_joints[i]+(pose.position[0]-start_joints[i])*k/5 if i==0 else 0
                   for i in range(7)] for k in range(6)]
        return N(ok=True,trajectory=N(joint_positions=rows),error=None)
    def tick(command):
        if control['total_ticks']>=budget:return False
        commands.append((q[:],command[:]))
        for i in range(7):q[i]+=lag*(command[i]-q[i])
        control['total_ticks']+=1;control['ticks']+=1
        return True
    env=dict(math=math,get_robot_state=state,plan_motion=plan,control_tick=tick,
             control_state=control,report=report,TOTAL_ACTION_BUDGET=budget,frame='robot_base',
             Pose=lambda position,quaternion,frame:N(position=position))
    exec(compile(functions,'extracted_policy','exec'),env)
    arrived=env['move']([goal,0,0],[1,0,0,0],tolerance=tolerance)
    return arrived,control,report,commands,counter[0]

arrived,ctl,report,commands,plans=exercise(1.0)
assert arrived and ctl['total_ticks']<1000
assert max(max(abs(a-b) for a,b in zip(actual,command)) for actual,command in commands)<=.037000001
assert any(commands[i][1]==commands[i-1][1] for i in range(1,len(commands)))
lag_ticks=ctl['total_ticks']
arrived,ctl,report,commands,plans=exercise(1.0,budget=37,lag=0)
assert not arrived and ctl['total_ticks']==37
assert report['motions'][-1]['reason']=='total_budget_exhausted'
arrived,ctl,report,commands,plans=exercise(.005,tolerance=.001)
assert arrived and 0<ctl['total_ticks']<1000
arrived,ctl,report,commands,plans=exercise(.15,failures=2)
assert arrived and len(report['motions'][-1]['planning_errors'])==2
assert report['motions'][-1]['planning_errors'][0]['details']=={'start_state_feasible':True}
arrived,ctl,report,commands,plans=exercise(.15,failures=99)
assert not arrived and plans==3 and ctl['total_ticks']==0
arrived,ctl,report,commands,plans=exercise(.15,invalid=True)
assert not arrived and plans==3 and ctl['total_ticks']==0
print(json.dumps({'mock_checks':'passed','lagged_curve_ticks':lag_ticks,
                  'checks':['lag_gate','repeated_intermediates','global_budget_only',
                  'short_plan_physics_progress','compute_retry_details','compute_exhaustion',
                  'reject_unbound_trajectory'],'simulation_started':False}))
