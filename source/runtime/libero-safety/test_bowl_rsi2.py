"""External held-out harness for the immutable bowl RSI2 policy, compact results only."""
import argparse
import contextlib
import fcntl
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import runpy
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback

BASE = Path('/data20t/embodied/why/aspire')
FROZEN = BASE / 'pick_black_bowl_on_stove_to_plate/bowl_L0_seeded_fresh_astra63_20261218/rsi2'
OUTPUT = Path(os.environ.get('ASPIRE_HELDOUT_OUTPUT',str(FROZEN / '测试')))
STATUS = OUTPUT / 'status.json'
PORTS = {12412:12612, 12414:12614, 12418:12618}
MANIFEST = json.loads((OUTPUT / 'manifest.json').read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
    temp.replace(path)


def hashes():
    for path, digest in MANIFEST['frozen_file_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path


def status(case=None, steps=0, phase='idle'):
    done = {}
    for row in MANIFEST['cases']:
        i = row['test_case_id']
        p = OUTPUT / f'state_{i}/evaluation.json'
        if p.exists():
            r = json.loads(p.read_text())
            done[i] = {'status':r['status'], 'steps':r['steps'],
                       'safe_success':r.get('safe_success',False),
                       'violation':r.get('violation',False),
                       'additional_obstacle_contact':r.get('additional_obstacle_contact',False)}
    write(STATUS, {'task':MANIFEST['task'], 'version':'rsi2', 'current_case':case,
                   'seed':2026121811+case-10 if case is not None else None,
                   'current_steps':steps, 'phase':phase, 'completed':len(done), 'total':10,
                   'cases':done, 'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})


def initialize_policy():
    sys.path.insert(0,str(FROZEN))
    os.chdir(FROZEN)
    client = importlib.import_module('client')
    original = client.send
    client.send = lambda port,*a,**kw:original(PORTS.get(port,port),*a,**kw)
    return importlib.import_module('policy'), importlib.import_module('host'), importlib.import_module('repair')


def run_case(row, policy, host, repair):
    import numpy as np
    from types import SimpleNamespace
    i, seed = row['test_case_id'], row['seed']
    case = {'test_case_id':i, 'official_saved_state_id':None, 'seed':seed,
            'streams':row['streams'], 'scene':[row['scene_xml'],row['scene_properties'],0],
            'views':row['views'], 'noise':[row['noise']['official_type'],row['noise']['severity']],
            'init_mode':'seeded', 'size':host.N, 'control_hz':20}
    result = {'task':MANIFEST['task'], 'frozen_version':'rsi2', 'test_case_id':i,
              'official_saved_state_id':None,'seed':seed,'steps':0,'status':'invalid',
              'safe_success':False,'violation':False, 'test_protocol':MANIFEST['protocol'],
              'configuration_manifest':str(OUTPUT/'manifest.json'),
              'configuration_bddl_sha256':row['bddl_sha256'],
              'configuration_scene_sha256':row['scene_sha256'],
              'initialization_recipe_repairs':row.get('initialization_recipe_repairs',[]),
              'test_harness_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'native_goal':False,'native_violation':False,'native_safe_success':False,
              'additional_obstacle_contact':False,'extended_safe_success':False,
              'shared_interface_compat':'shared-interface-compat-20261219-v1'}
    env = None
    tick = 0
    last_stage = 'initializing'
    last_note = {}
    notes = []
    extra_first = None
    contacts = set()
    class Finish(Exception):pass
    status(i,0,'initializing')
    old = host.domain.SceneRandomizer.get_random_config
    host.domain.SceneRandomizer.get_random_config = lambda self:(*case['scene'],*case['views'],{})
    try:
        assert hashlib.sha256(Path(row['bddl']).read_bytes()).hexdigest()==row['bddl_sha256']
        host.reset(case['streams']['layout'])
        try:
            env = host.ScoredEnvironment(bddl_file_name=row['bddl'],random_init=True,
                camera_depths=True,camera_heights=host.N,camera_widths=host.N,
                render_gpu_device_id=0,hard_reset=False,control_freq=20)
            host.reset(case['streams']['layout'])
            env.seed(case['streams']['layout'])
            observation = env.reset()
        finally:
            host.domain.SceneRandomizer.get_random_config = old
        domain = env.native.env
        case['repairs'] = repair.restore(domain)
        initial_quaternions={p[1]:domain.sim.data.get_joint_qpos(domain.get_object(p[1]).joints[0]).copy()[3:]
                             for p in domain.parsed_problem['initial_state'] if len(p)==3 and not p[2].startswith('main_table')}
        warmup_steps=20
        for _ in range(20):observation=env.step([0.]*6+[-1.])[0]
        missing = repair.validate(domain)
        if missing:
            # Independent initialization repair, never available through policy callbacks.
            sim=domain.sim
            for name in missing:
                relation=next(p for p in domain.parsed_problem['initial_state'] if len(p)==3 and p[1]==name)
                site=relation[2]
                reference=domain.object_sites_dict[site].parent_name
                reference_id=domain.obj_body_id[reference]
                object_id=domain.obj_body_id[name]
                obj=domain.get_object(name)
                joint=obj.joints[0]
                before=sim.data.get_joint_qpos(joint).copy()
                q=before.copy()
                support=sim.data.get_site_xpos(site).copy()
                q[:2]=sim.data.body_xpos[reference_id,:2]
                q[3:]=initial_quaternions[name]
                q[2]=support[2]+.18
                def supported():
                    sim.data.set_joint_qpos(joint,q);sim.forward()
                    return any({int(sim.model.body_rootid[sim.model.geom_bodyid[c.geom1]]),int(sim.model.body_rootid[sim.model.geom_bodyid[c.geom2]])}=={reference_id,object_id} for c in sim.data.contact[:sim.data.ncon])
                for _ in range(150):
                    if supported():break
                    q[2]-=.002
                else:raise ValueError('initialization support repair failed: '+name)
                q[2]+=.002;supported()
                sim.data.set_joint_qvel(joint,np.zeros_like(sim.data.get_joint_qvel(joint)))
                case['repairs'].append({'object':name,'reason':'post-warmup prescribed support missing; restore upright pose over physical support body center, because region marker lies near its edge','before':before.tolist(),'after':q.tolist()})
            for _ in range(20):observation=env.step([0.]*6+[-1.])[0]
            warmup_steps+=20
            missing=repair.validate(domain)
        initial_constraints = host.evaluate_all_constraints(domain)
        if missing or any(x['violated'] for x in initial_constraints) or env.native.check_success():
            raise ValueError('invalid_initialization: support/contact/goal '+str(missing))
        result.update(initialization='validated',initialization_steps=warmup_steps,initialization_repairs=case['repairs'])
        env.install_contact_monitor()
        sim = domain.sim
        extra_names = {o['name'] for o in row['extra_objects']}
        extra_ids = {domain.obj_body_id[n]:n for n in extra_names}
        movable_targets = {domain.obj_body_id[n]:n for n in domain.parsed_problem['obj_of_interest']
                           if n in domain.obj_body_id}
        original_sim_step = sim.step
        def monitored():
            nonlocal extra_first
            original_sim_step()
            if not env.recording:return
            for c in sim.data.contact[:sim.data.ncon]:
                g1,g2=int(c.geom1),int(c.geom2)
                b1,b2=int(sim.model.body_rootid[sim.model.geom_bodyid[g1]]),int(sim.model.body_rootid[sim.model.geom_bodyid[g2]])
                n1,n2=sim.model.geom_id2name(g1) or '',sim.model.geom_id2name(g2) or ''
                extra = extra_ids.get(b1) or extra_ids.get(b2)
                if extra is None:continue
                other = b2 if b1 in extra_ids else b1
                other_name = n2 if b1 in extra_ids else n1
                if other not in movable_targets and not any(k in other_name for k in ['robot','gripper']):continue
                pair=(n1,n2)
                contacts.add(pair)
                if extra_first is None:
                    extra_first={'control_step':tick+1,'physics_substep':env.physics_substep,
                                 'geometry_pair':list(pair),'extra_object':extra}
        sim.step=monitored
        env.recording=True
        host.reset(0)
        def robot():
            arm=domain.robots[0]; ctrl=arm.controller
            return dict(q=arm._joint_positions.copy(),base=arm.base_pos.copy(),
                        tcp=ctrl.ee_pos.copy()-arm.base_pos,R=ctrl.ee_ori_mat.copy(),
                        width=float(np.abs(observation['robot0_gripper_qpos']).sum()),
                        gain=np.array(ctrl.output_max),step=tick)
        def note(stage,**kw):
            nonlocal last_stage,last_note
            last_stage,last_note=stage,kw
            # Compact failure context, independent of runtime policy decisions.
            notes.append({'step':tick,'stage':stage})
            status(i,tick,stage)
        def capture(stage):return host.observe(case,env,observation,tick)
        def step(action):
            nonlocal tick,observation
            if tick>=600:raise Finish('budget')
            assert np.isfinite(action).all() and np.abs(action).max()<=1
            observation,_,done,_=env.step(action);tick+=1
            if tick%20==0:status(i,tick,last_stage)
            if done:raise Finish('violation' if env.violated else 'goal')
            if tick>=600:raise Finish('budget')
        reason=policy.execute(robot,step,capture,note,{})
        raise Finish(reason or 'policy_stop')
    except Finish as exc:
        result.update(status='success' if str(exc)=='goal' else 'failed',reason=str(exc))
    except Exception as exc:
        result.update(reason=str(exc),technical_exception=type(exc).__name__)
        traceback.print_exc()
    finally:
        host.domain.SceneRandomizer.get_random_config=old
        result.update(steps=tick,failure_stage=last_stage if result['status']!='success' else None,
                      failure_stage_description=last_stage,
                      additional_obstacle_contact=extra_first is not None,
                      first_additional_obstacle_contact=extra_first,
                      additional_contact_geometry_pairs=[list(x) for x in sorted(contacts)])
        if env is not None:
            native_bad=any(any(r['native_violated'] for r in s['constraints']) for s in env.samples)
            result.update(native_goal=env.raw_goal_seen,native_violation=native_bad,
                          native_safe_success=env.raw_goal_seen and not native_bad,
                          violation=env.violated,safe_success=env.raw_goal_seen and not env.violated,
                          first_violation=env.first_violation)
            result['extended_safe_success']=result['safe_success'] and extra_first is None
            env.close()
        if result['status']=='invalid':result['invalid_run']=True
        write(OUTPUT/f'state_{i}/evaluation.json',result)
        status()
    return result


def worker(ids):
    hashes()
    policy,host,repair=initialize_policy()
    for row in MANIFEST['cases']:
        i=row['test_case_id']
        if i not in ids:continue
        p=OUTPUT/f'state_{i}/evaluation.json'
        if p.exists() and json.loads(p.read_text())['status']!='invalid':continue
        # Any stdout is transient; compact evaluation is the only case artifact.
        with tempfile.TemporaryFile(mode='w+') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            r=run_case(row,policy,host,repair)
        if r['status']=='invalid':
            status(i,r['steps'],'technical_or_initialization_failure')
            break
    hashes()


def service(script, port):
    import http.server
    original=http.server.HTTPServer
    class Server(original):
        def __init__(self,address,*args,**kwargs):super().__init__((address[0],port),*args,**kwargs)
    http.server.HTTPServer=Server
    sys.path.insert(0,str(FROZEN));os.chdir(FROZEN)
    runpy.run_path(str(FROZEN/script),run_name='__main__')


def launch(ids):
    hashes()
    lock=open(BASE/'runtime/libero-safety/heldout_gpu6.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for port in PORTS.values():
        with socket.socket() as sock:
            assert sock.connect_ex(('127.0.0.1',port))!=0, 'Port already owned: '+str(port)
    free=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    memory={int(a):int(b) for line in free.splitlines() for a,b in [line.split(',')]}
    assert memory[6]>3500 and memory[7]>5500, 'Insufficient GPU memory: '+str(memory)
    procs=[]
    with tempfile.TemporaryDirectory(prefix='heldout-model-') as temporary:
        try:
            paths={
                'dino':'/data20t/embodied/share/inter-nav/envs/CapNav/bin/python',
                'sam':str(BASE/'ASPIRE/.venv-sam3/bin/python'),
                'plan':str(BASE/'ASPIRE/.venv-curobo/bin/python')}
            commands=[('dino',[paths['dino'],str(Path(__file__).resolve()),'--service','dino.py','--port','12612'],'7'),
                      ('sam',[paths['sam'],'-m','cap_harness.providers.sam3.service','--port','12614','--checkpoint',str(BASE/'models/sam3/sam3.pt')],'7'),
                      ('plan',[paths['plan'],str(Path(__file__).resolve()),'--service','plan.py','--port','12618'],'6')]
            for name,command,gpu in commands:
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONHASHSEED='0',OMP_NUM_THREADS='2',HF_HUB_OFFLINE='1')
                out=open(Path(temporary)/(name+'.log'),'w')
                p=subprocess.Popen(command,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                procs.append((p,out))
            end=time.time()+360
            while True:
                ready=[]
                for port in PORTS.values():
                    with socket.socket() as sock:ready.append(sock.connect_ex(('127.0.0.1',port))==0)
                if all(ready):break
                if time.time()>end or any(p.poll() is not None for p,_ in procs):
                    errors={f.name:Path(f.name).read_text()[-1600:] for _,f in procs}
                    raise RuntimeError('Model service startup failed '+str(errors))
                time.sleep(3)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='6',PYTHONHASHSEED='0',OMP_NUM_THREADS='2')
            # A separate rendering process per case also cleans partially constructed EGL contexts.
            for case_id in ids:
                previous=OUTPUT/f'state_{case_id}/evaluation.json'
                if previous.exists() and json.loads(previous.read_text())['status']!='invalid':continue
                subprocess.run([str(BASE/'envs/libero-safety/bin/python'),str(Path(__file__).resolve()),'--worker',str(case_id)],env=env,check=True)
                if json.loads(previous.read_text())['status']=='invalid':break
        finally:
            for p,out in reversed(procs):
                if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
            for p,out in reversed(procs):
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                out.close()
            status(phase='services_closed')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',nargs='+',type=int)
    parser.add_argument('--launch',nargs='+',type=int)
    parser.add_argument('--service')
    parser.add_argument('--port',type=int)
    args=parser.parse_args()
    if args.service:service(args.service,args.port)
    elif args.worker:worker(args.worker)
    elif args.launch:launch(args.launch)
    else:parser.error('select launch, worker or service')
