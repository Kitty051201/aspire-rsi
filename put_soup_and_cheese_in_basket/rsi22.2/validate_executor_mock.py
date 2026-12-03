from pathlib import Path
import ast, json, numpy as np
from cap_harness.runtime import ProgramExecutor, _ProgramValidator
from cap_harness.registry import ToolRegistry
from cap_harness.contracts import RobotState, Pose, Trajectory, PlanResult
from cap_harness.errors import ApiError,ErrorCode
from cap_harness.artifacts import Serializer
b=Path(__file__).resolve().parent
source=(b/"RSI22_2.py").read_text()
_ProgramValidator().visit(ast.parse(source))
parts=[ast.get_source_segment(source,n) for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in {"move","distance"}]
def check(goal,tol,failures,budget,lag):
 q=np.zeros(7);calls=[0];ticks=[0]
 def state():
  return RobotState(q,np.zeros(7),Pose([q[0],0,0],[1,0,0,0],"robot_base"),0.0,"robot_base",embodiment="libero")
 def plan(goal,start_joints=None):
  calls[0]+=1
  if calls[0]<=failures:
   return PlanResult(False,error=ApiError(ErrorCode.PLANNING_FAILED,"no_result",details={"start_state_feasible":True}))
  end=q.copy();end[0]=goal.position[0]
  rows=np.array([q+(end-q)*k/5 for k in range(6)])
  return PlanResult(True,trajectory=Trajectory(rows,dt_s=.05,joint_names=state().joint_names["primary"],planner="mock_full_arm",collision_aware=True,expected_start=state(),embodiment="libero"))
 def tick(command):
  ticks[0]+=1;q[:]+=lag*(np.asarray(command)-q)
  return True
 registry=ToolRegistry()
 for name,fn in [("get_robot_state",state),("plan_motion",plan),("move_to_joints",tick)]:
  registry.register(fn,name=name,layer="shared_atomic",capability="planning",public=True)
 code="import math\nTOTAL_ACTION_BUDGET="+str(budget)+"\nframe='robot_base'\nreport={'motions':[]}\ncontrol_state={'stopped':False,'ticks':0,'total_ticks':0}\n"
 code+="def control_tick(joints):\n    control_state['total_ticks']+=1\n    control_state['ticks']+=1\n    return move_to_joints(joints)\n"
 code+="\n".join(parts)
 code+="\narrived=move("+repr([goal,0,0])+",[1,0,0,0],tolerance="+repr(tol)+")\nresult={'arrived':arrived,'report':report,'steps':control_state['total_ticks']}\n"
 result=ProgramExecutor(registry).execute_program(code)
 assert result.ok,result.error
 json.dumps(Serializer(b).encode(result.result,b/'mock_arrays'))
 return result.result,ticks[0],calls[0]
x,t,c=check(.15,.012,2,1000,.25)
assert x["arrived"] and len(x["report"]["motions"][0]["planning_errors"])==2
assert x["report"]["motions"][0]["planning_errors"][0]["details"]["start_state_feasible"] is True
x,t,c=check(.005,.001,0,1000,.25)
assert x["arrived"] and t>0
x,t,c=check(.15,.012,99,1000,.25)
assert not x["arrived"] and t==0 and c==3
x,t,c=check(.15,.012,0,37,0)
assert not x["arrived"] and t==37
print(json.dumps({"actual_executor_mock":"passed","full_policy_validator":"passed","structured_error_json":"passed","short_plan_physics":"passed","global_budget_only":"passed","simulation_started":False}))
