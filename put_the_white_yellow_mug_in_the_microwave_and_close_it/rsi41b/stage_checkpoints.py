"""Host-only experiment reset snapshots. Never exposed to the policy namespace.

policy_memory.json contains only previously accepted RGB-D estimates and public
robot poses; environment.pkl is read only by the host environment adapter.
"""
from pathlib import Path
import copy,hashlib,json,pickle,random
import numpy as np
from safety_adapter import SafetyAdapter

BASE=Path(__file__).resolve().parent
ADAPTER_FIELDS=['_raw_observation','_elapsed_steps','_last_reward','_last_native_info','_last_terminated','_last_truncated']
SCORE_FIELDS=['recording','violated','raw_goal_seen','terminal','first_violation','samples','cached','initialization','initial_problem','substep_violations','first_substep','physics_substep','initial_monitor','initial_contacts','allowed_contacts','allowed_contacts_truncated']

def simple(v):
    if v is None or isinstance(v,(str,bool,int,float,np.generic,np.ndarray)):return True
    if isinstance(v,(list,tuple)):return all(simple(a) for a in v)
    if isinstance(v,dict):return all(simple(k) and simple(a) for k,a in v.items())
    return False

def attributes(obj):
    return {k:copy.deepcopy(v) for k,v in vars(obj).items() if simple(v)}

def snapshot(adapter):
    scored=adapter._require_env();env=scored.native.env;sim=env.sim
    robots=[]
    for robot in env.robots:
        buffers={k:copy.deepcopy(v) for k,v in vars(robot).items() if k.startswith('recent_') and hasattr(v,'__dict__')}
        robots.append({'controller':attributes(robot.controller),'robot':attributes(robot),'buffers':buffers,'gripper':attributes(robot.gripper)})
    return {'state':sim.get_state().flatten().copy(),
        'physics':{k:np.array(getattr(sim.data,k),copy=True) for k in ['ctrl','qacc_warmstart','qfrc_applied','xfrc_applied','mocap_pos','mocap_quat','userdata'] if hasattr(sim.data,k)},
        'environment':attributes(env),'robots':robots,
        'observables':{k:attributes(v) for k,v in env._observables.items()},
        'adapter':{k:copy.deepcopy(getattr(adapter,k)) for k in ADAPTER_FIELDS},
        'score':{k:copy.deepcopy(getattr(scored,k)) for k in SCORE_FIELDS},
        'numpy_random':np.random.get_state(),'python_random':random.getstate()}

def restore(adapter,data):
    scored=adapter._require_env();env=scored.native.env;sim=env.sim
    sim.set_state_from_flattened(data['state']);sim.forward()
    for k,v in data['physics'].items():getattr(sim.data,k)[:]=v
    for k,v in data['environment'].items():setattr(env,k,copy.deepcopy(v))
    for robot,values in zip(env.robots,data['robots']):
        for obj,fields in [(robot.controller,values['controller']),(robot,values['robot']),(robot.gripper,values['gripper'])]:
            for k,v in fields.items():setattr(obj,k,copy.deepcopy(v))
        for k,v in values['buffers'].items():setattr(robot,k,copy.deepcopy(v))
    for name,fields in data['observables'].items():
        for k,v in fields.items():setattr(env._observables[name],k,copy.deepcopy(v))
    for k,v in data['adapter'].items():setattr(adapter,k,copy.deepcopy(v))
    for k,v in data['score'].items():setattr(scored,k,copy.deepcopy(v))
    np.random.set_state(data['numpy_random']);random.setstate(data['python_random'])
    return adapter.get_observation()

class StageAdapter(SafetyAdapter):
    checkpoint_path=None
    def reset(self,task_ref,seed):
        observer=self._run_observer;self._run_observer=None
        try:
            super().reset(task_ref,seed)
            with (Path(self.checkpoint_path)/'environment.pkl').open('rb') as f:data=pickle.load(f)
            self.stage_prefix_steps=int(data['adapter']['_elapsed_steps'])
            restore(self,data)
            # Preserve physics/controller state; reset suffix-only counters.
            self._elapsed_steps=0
            scored=self._require_env()
            scored.samples=[];scored.first_violation=None;scored.allowed_contacts={}
            scored.substep_violations={};scored.first_substep=None;scored.physics_substep=0
            scored.cached=None;scored.terminal=False;scored.violated=False
            scored.native.env.timestep=5;scored.native.env.done=False
            observation=self.get_observation()
        finally:self._run_observer=observer
        if observer is not None:observer.on_reset(observation,self.task_metadata.to_manifest_record())
        return observation

def install_stage_memory(runner,path):
    """Inject only an audited perception-memory dictionary, never host state."""
    from types import MappingProxyType
    memory=json.loads((Path(path)/'policy_memory.json').read_text())
    assert set(memory)<= {'stage','prefix_steps','cup','lifted','interior','appliance','door','protected','grasp','home','opening_verification','source'}
    source=Path(memory['source'])
    first=sorted((source/'trace').glob('perception_*_appliance.npz'))[0]
    with np.load(first) as data:
        points=data['points'].tolist()
        memory['appliance_reference']={'points':points,'box':np.quantile(points,[.02,.98],axis=0).T.tolist(),'center':np.median(points,axis=0).tolist(),'camera':str(data['camera']),'query':str(data['recognized_name']),'score':float(data['score']),'observed_step':int(data['observed_step'])}
    initial=json.loads((source/'observations/steps.jsonl').read_text().splitlines()[0])
    memory['home_joints']=initial['robot_state']['joint_positions']['primary']['$array_inline']
    original=runner.ProgramExecutor
    class StageExecutor(original):
        def public_namespace(self):
            return MappingProxyType({**super().public_namespace(),'stage_memory':copy.deepcopy(memory)})
    runner.ProgramExecutor=StageExecutor
