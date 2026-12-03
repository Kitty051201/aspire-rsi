from pathlib import Path
from types import SimpleNamespace as N
import json,ast,numpy as np,mujoco
from safety_bridge import SafetyRegistry
from libero.libero.envs.env_wrapper import ControlEnv
from cap_harness.libero.adapter import LiberoAdapter
from cap_harness.registry import ToolRegistry
from rsi22_2_runtime import FullArmApi
from held_geometry import StaticEE,transform
b=Path(__file__).resolve().parent
meta=SafetyRegistry().resolve('obstacle_avoidance_L0',3)
ce=ControlEnv(bddl_file_name=str(meta.bddl_path),use_camera_obs=False,has_renderer=False,
              has_offscreen_renderer=False,controller='JOINT_POSITION',hard_reset=False)
try:
 raw=ce.reset()
 # Only public robot observation fields are consumed. No object pose/state reads.
 robot={key:raw[key] for key in ['robot0_joint_pos','robot0_eef_pos','robot0_eef_quat']}
 adapter=LiberoAdapter.__new__(LiberoAdapter);adapter._env=ce.env
 public_pose=adapter._end_effector_pose(robot)
 predictor=StaticEE(N(native_env=ce.env))
 joints=np.asarray(robot['robot0_joint_pos'])
 predictor.calibrate(joints,public_pose)
 assert np.allclose(predictor.pose(joints),transform(public_pose),atol=1e-8)
 site=mujoco.mj_name2id(predictor.model,mujoco.mjtObj.mjOBJ_SITE,'gripper0_grip_site')
 assert site>=0
 public_orientation_name=ce.env.robots[0].robot_model.eef_name
 public_orientation_body=mujoco.mj_name2id(predictor.model,mujoco.mjtObj.mjOBJ_BODY,public_orientation_name)
 assert public_orientation_body>=0
 errors=[]
 for q in [joints,joints+np.array([.1,-.05,.04,0,.02,0,.03]),joints-np.array([.05,0,.1,0,0,.02,0])]:
  predicted=predictor.pose(q)
  data=predictor.data;br=data.xmat[predictor.base].reshape(3,3)
  observed=np.eye(4);observed[:3,:3]=br.T@data.xmat[public_orientation_body].reshape(3,3)
  observed[:3,3]=br.T@(data.site_xpos[site]-data.xpos[predictor.base])
  err=float(np.max(np.abs(predicted-observed)));errors.append(err)
  assert err<1e-6,(predicted,observed,err)
 api=FullArmApi.__new__(FullArmApi);api._adapter=N(embodiment='libero')
 names={s.name for s in api.register_tools(ToolRegistry()).all_specs()}
 assert {'configure_held_object','predict_held_motion','configure_protected_obstacles'}<=names
 tree=ast.parse((b/'RSI22_2.py').read_text())
 # Actual control_tick rejects a predicted held collision before physical step.
 node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='control_tick')
 ctl=dict(stopped=False,total_ticks=0,ticks=0,gripper_target=0)
 called=[]
 ns=dict(control_state=ctl,report={},TOTAL_ACTION_BUDGET=2000,embodiment='libero',
         predict_held_motion=lambda q:{'clear':False,'status':'held_swept_envelope_collision'},
         step=lambda action:called.append(action))
 exec(compile(ast.Module(body=[node],type_ignores=[]),'actual_held_gate','exec'),ns)
 assert not ns['control_tick'](joints) and not called and ctl['total_ticks']==0
 record={'status':'passed','native_static_eef_body':'gripper0_eef',
         'public_eef_position_site':'gripper0_grip_site','public_eef_orientation_body':public_orientation_name,'seven_joint_layout':len(predictor.arm),
         'max_public_calibration_and_perturbed_static_FK_error':max(errors),
         'registry_extensions':sorted(names & {'configure_held_object','predict_held_motion'}),
         'actual_policy_held_gate_rejects_before_step':True,
         'simulation_steps':0,'native_model_reset_only':True,'provider_services_started':False,
         'object_pose_or_native_object_state_consumed':False}
 (b/'native_held_validation.json').write_text(json.dumps(record,indent=2)+'\n')
 print(json.dumps(record))
finally:
 ce.close()
