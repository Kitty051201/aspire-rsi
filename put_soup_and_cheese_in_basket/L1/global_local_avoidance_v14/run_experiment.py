"""GLOBAL_LOCAL_V14 states0-9 development runner with bounded independent simulations. --plan/--status never launch providers or episodes."""
import argparse
import tempfile
import ast
import fcntl
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
ROUND = BASE/'series/GLOBAL_LOCAL_V14'
DEV = list(range(10))
DEFAULT_STATES = [0]
PORTS = {'sam3':10184,'pyroki':10186,'curobo':10188}
ENV = ROOT/'runtime/libero-safety/environment.sh'
RUNTIME_FILES = ['policy.py','run_experiment.py','safety_adapter.py','initialization.py','state_layout.py','rsi22_2_runtime.py','held_geometry.py','audit_recording.py','rsi22_2_curobo_service.py','panda_collision.yml','collision_model.json','ball_perception.py','holding_flow.py','local_motion.py']


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stop_process(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=25)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def interrupted(signum, frame):
    raise KeyboardInterrupt('Received signal '+str(signum))


def scoped_stop():
    control = read(ROUND/'.controller.json', {})
    pid = control.get('pid')
    proc = Path('/proc')/str(pid)
    if not pid or not proc.exists():
        print('No active GLOBAL_LOCAL_V14 controller.')
        return
    command = (proc/'cmdline').read_bytes()
    start = (proc/'stat').read_text().split()[21]
    arguments = command.split(b'\0')
    absolute = str(BASE/'run_experiment.py').encode() in arguments
    relative = b'run_experiment.py' in arguments and (proc/'cwd').resolve() == BASE.resolve()
    if not (absolute or relative) or start != control['start_ticks']:
        raise RuntimeError('Controller identity mismatch; no process stopped')
    os.kill(pid, signal.SIGTERM)
    print('Requested GLOBAL_LOCAL_V14 shutdown; controller cleans up its private worker/providers.')


def service_script(gpu, sam_gpu):
    source = (ROOT/'ASPIRE/scripts/supervise_services.sh').read_text()
    old = 'REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"'
    assert source.count(old) == 1
    source = source.replace(old, 'REPO_ROOT="'+str(ROOT/'ASPIRE')+'"')
    old = 'profile = environments.load_profile(profile_name, repo)'
    assert source.count(old) == 1
    source = source.replace(old, 'profile = environments.load_profile("why-rtx4090", repo)\nprofile["gpus"] = {name:int(profile_name) for name in profile["gpus"]}\nprofile["gpus"]["sam3"] = '+str(sam_gpu)+'\nprofile["ports"] = '+repr(PORTS))
    source = source.replace('    spec = topo["providers"][name]', '    spec = dict(topo["providers"][name])\n    if name == "curobo": spec["module"] = "rsi22_2_curobo_service"')
    source = source.replace('set -euo pipefail', 'set -euo pipefail\nexport PYTHONPATH="'+str(BASE)+':'+str(ROOT/'ASPIRE/src')+'"\nexport CAP_HARNESS_CUROBO_PANDA_CONFIG="'+str(BASE/'panda_collision.yml')+'"\nexport CAP_HARNESS_CUROBO_DISABLE_COLLISION=0')
    # Execute the exact embedded resolver without the surrounding service shell.
    embedded = source.split("<<'PY'\n", 1)[1].split('\nPY\n', 1)[0]
    result = subprocess.run([str(ROOT/'envs/libero-safety/bin/python'),'-B','-',str(ROOT/'ASPIRE'),str(gpu),','.join(PORTS)],
        input=embedded, text=True, capture_output=True, env={**os.environ,'PYTHONPATH':str(ROOT/'ASPIRE/src')}, check=True)
    rows = [line.split('|') for line in result.stdout.strip().splitlines()]
    assert len(rows) == 3 and {row[0] for row in rows} == set(PORTS), result.stdout
    for row in rows:
        assert int(row[3]) == PORTS[row[0]]
        assert row[4] == '' or int(row[4]) == (sam_gpu if row[0] == 'sam3' else gpu)
        assert (ROOT/'ASPIRE'/row[1]/'bin/python').is_file()
    subprocess.run(['bash','-n'], input=source, text=True, check=True)
    return source, rows


def environment_command(args, extra):
    return ['bash','-lc','source "$1"; export CUDA_VISIBLE_DEVICES="$2" MUJOCO_EGL_DEVICE_ID="$2" MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1; shift 2; exec python -B "$@"',
        'put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket-GLOBAL_LOCAL_V14',str(ENV),str(args.gpu),str(BASE/'run_experiment.py'),'--run-label',ROUND.name,*extra]


def preflight(args):
    for name in RUNTIME_FILES:
        ast.parse((BASE/name).read_text(), filename=name) if name.endswith('.py') else None
    subprocess.run(environment_command(args, ['--preflight']), check=True, cwd=BASE)
    return service_script(args.gpu, args.sam_gpu)


def initialization_check(args):
    import tempfile
    from safety_adapter import SafetyRegistry, SafetyAdapter
    from initialization import InitializationInvalid
    selected = args.states if args.states is not None else DEFAULT_STATES
    registry = SafetyRegistry()
    metadata = registry.resolve('obstacle_avoidance_L1', 3)
    assert metadata.init_state_count == 50
    invalid = []
    # Temporary score outputs are removed automatically; only problems persist.
    with tempfile.TemporaryDirectory(prefix='.init_check_', dir=BASE) as temporary:
        for index in selected:
            os.environ['SAFETY_EVIDENCE_DIR'] = temporary
            adapter = SafetyAdapter(registry=registry, init_mode='saved', horizon=2005, camera_width=128, camera_height=128)
            try:
                adapter.reset(metadata, index+1)
                print(json.dumps({'state':index,'initialization':'PASSED'}), flush=True)
            except InitializationInvalid:
                invalid.append(index)
            finally:
                adapter.close()
            score = read(Path(temporary)/'safety_result.json')
            if index in invalid:
                score.update(official_state_index=index, policy_executed=False)
                group = 'development' if index in DEV else 'holdout'
                path = ROUND/group/f'state_{index}'/'evaluation.json'
                if path.exists():
                    raise RuntimeError('Initialization problem observed; existing evaluation preserved: '+str(path))
                write(path, score)
                print(json.dumps({'state':index,'initialization':'initialization_invalid'}), flush=True)
    print(json.dumps({'checked':len(selected),'invalid_states':invalid,'policy_episodes':0}))
    if invalid:
        raise SystemExit(2)


def worker(args):
    frozen = read(ROUND/'plan.json')['runtime_sha256']
    assert set(frozen) == set(RUNTIME_FILES)
    for name, digest in frozen.items():
        assert sha(BASE/name) == digest, 'Frozen runtime changed: '+name
    from safety_adapter import SafetyRegistry, SafetyAdapter
    from initialization import InitializationInvalid
    from state_layout import flatten_episode, update_manifest
    import cap_harness.run as runner
    destination = ROUND/'development'/f'state_{args.state_index}'
    destination.mkdir(parents=True, exist_ok=True)
    os.environ.update(SAFETY_EVIDENCE_DIR=str(destination), CAP_HARNESS_STATE_FLAT_ROOT='1', CAP_HARNESS_SAM3_URL='http://127.0.0.1:10184')
    runner.LiberoSuiteRegistry, runner.LiberoAdapter = SafetyRegistry, SafetyAdapter
    runner.PyRokiProvider = functools.partial(runner.PyRokiProvider, base_url='http://127.0.0.1:10186')
    os.environ['CAP_HARNESS_CUROBO_URL']='http://127.0.0.1:10188'
    from audit_recording import install
    install(runner,destination)
    snapshot = ROUND/'program_snapshot.py'
    assert sha(snapshot) == args.digest
    try:
        outcome = runner.run_program(benchmark='libero-pro', suite='obstacle_avoidance_L1', task_id=3,
            seed=args.state_index+1, program_path=snapshot, output_root=destination/'_episode', max_steps=2005,
            camera_width=512, camera_height=512, init_mode='saved', flat_layout=True, capture_videos=True)
        native_directory, program_ok = outcome.run_dir, outcome.program_ok
    except InitializationInvalid:
        native_directory, program_ok = destination/'_episode', False
    record = {'benchmark':'LIBERO-Safety','official_suite':'obstacle_avoidance','level':1,'task_id':3,
        'policy':'GLOBAL_LOCAL_V14','policy_sha256':args.digest,'official_state_index':args.state_index,'seed_selector':args.state_index+1,
        'action_budget':2000,'program_ok':program_ok,'development_only':True,
        'simulation_gpu':args.gpu,'provider_gpus':{'curobo':read(ROUND/'plan.json')['gpu'],'sam3':read(ROUND/'plan.json')['sam_gpu']}}
    evaluation = flatten_episode(destination, native_directory, destination, record)
    report=read(destination/'policy_report.json',{}) or {}
    service_errors=sorted({str(call.get('tool'))+':'+str(call['failure_code']) for call in report.get('calls',[])
        if call.get('failure_code') in ('provider_unavailable','timeout','provider_error')})
    evaluation['initial_state_modified']=True
    evaluation['comparison_scope']='User-repaired basket state0; not directly comparable to original-state RSI4 scores'
    evaluation['official_criterion']=OFFICIAL_CRITERION
    evaluation['technical_error']=bool(not evaluation.get('safe_task_success') and service_errors)
    evaluation['service_errors']=service_errors
    evaluation['evaluation_valid']=bool(evaluation.get('valid_episode') and program_ok and not evaluation['technical_error'])
    write(destination/'evaluation.json',evaluation)
    write(destination/'outcome.json', evaluation['execution'])
    update_manifest(destination)
    if evaluation.get('evaluation_status') == 'initialization_invalid': return
    if evaluation.get('valid_episode') is not True or not program_ok or evaluation['technical_error']:
        raise RuntimeError('Invalid initialization, service or program execution; evidence retained at '+str(destination))


def status():
    subprocess.run([sys.executable,'-B',str(BASE/'progress.py'),'--run-label',ROUND.name],check=True)


def unstarted_directory(path):
    if not path.exists():
        return True
    if path.is_symlink() or not path.is_dir():
        return False
    allowed = {'run.log', 'metadata', 'providers', 'providers.log'}
    if any(child.name not in allowed for child in path.iterdir()):
        return False
    metadata = path/'metadata'
    return not metadata.exists() or (metadata.is_dir() and not metadata.is_symlink() and
        all(child.name == 'manifest.json' and child.is_file() for child in metadata.iterdir()))


def run(args):
    states = args.states if args.states is not None else DEFAULT_STATES
    if not set(states) <= set(DEV):
        raise RuntimeError('Only development states0-9 are allowed')
    simulation_gpus=args.simulation_gpus or [args.gpu]
    if len(set(simulation_gpus))!=len(simulation_gpus) or min(simulation_gpus)<0:
        raise RuntimeError('Simulation GPUs must be distinct nonnegative indices')
    def free(gpu):
        return int(subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if free(args.gpu)<10240:raise RuntimeError('Planner GPU requires10GiB initial headroom')
    if free(args.sam_gpu)<8192:raise RuntimeError('SAM3 GPU requires8GiB initial headroom')
    if args.sam_gpu==args.gpu and free(args.gpu)<14336:raise RuntimeError('Combined providers require14GiB initial headroom')
    for gpu in simulation_gpus:
        if free(gpu)<6144:raise RuntimeError('Simulation GPU requires6GiB initial headroom: '+str(gpu))
    source,resolution=preflight(args)
    digest=sha(BASE/'policy.py')
    if any(not unstarted_directory(ROUND/'development'/f'state_{i}') for i in states):
        raise RuntimeError('Selected state has existing artifacts; no result overwritten')
    ROUND.mkdir(parents=True,exist_ok=True)
    with (BASE/'.baseline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for port in PORTS.values():
            with socket.socket() as connection:
                if connection.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Private provider port occupied: '+str(port))
        script=ROUND/'services.sh';script.write_text(source)
        snapshot=ROUND/'program_snapshot.py'
        if snapshot.exists():assert sha(snapshot)==digest
        else:shutil.copyfile(BASE/'policy.py',snapshot)
        write(ROUND/'plan.json',plan(args,resolution))
        write(ROUND/'.controller.json',{'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21]})
        temporary_providers=tempfile.TemporaryDirectory(prefix='why_l1_providers_')
        services=None;active={};completed=[];failed=[];pending=list(states);error=None
        signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
        def record_status(stage):
            running={str(row['state']):gpu for gpu,row in active.items()}
            write(ROUND/'status.json',{'status':stage,'selected_states':states,'completed':sorted(completed),
                'policy_failed_states':sorted(failed),'running_states':running,
                'current_state':min([row['state'] for row in active.values()]) if active else None,
                'pending_states':list(pending)})
        try:
            record_status('loading_providers')
            with (Path(temporary_providers.name)/'supervisor.log').open('ab') as log:
                services=subprocess.Popen(['bash','-lc','source "$1"; exec bash "$2" --profile "$3" --providers sam3,pyroki,curobo --log-dir "$4" --ready-timeout 600',
                    'put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket-providers',str(ROOT/'env.sh'),str(script),str(args.gpu),str(Path(temporary_providers.name)/'providers')],
                    cwd=ROOT/'ASPIRE',stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+600
            for port in PORTS.values():
                while True:
                    if services.poll() is not None:raise RuntimeError('Provider startup failed')
                    try:
                        urllib.request.urlopen(f'http://127.0.0.1:{port}/openapi.json',timeout=2).close();break
                    except Exception:
                        if time.monotonic()>deadline:raise TimeoutError('Provider readiness timeout')
                        time.sleep(2)
            from state_layout import provider_links,update_manifest
            while pending or active:
                may_schedule=not failed or args.continue_after_failure
                if may_schedule:
                    for gpu in simulation_gpus:
                        if gpu in active or not pending:continue
                        if free(args.sam_gpu)<3072 or free(gpu)<6144:
                            if not active:raise RuntimeError('Insufficient memory before next layout; no episode started')
                            continue
                        current=pending.pop(0);destination=ROUND/'development'/f'state_{current}'
                        destination.mkdir(parents=True,exist_ok=True)
                        log=(destination/'run.log').open('ab')
                        worker_args=argparse.Namespace(gpu=gpu)
                        cmd=environment_command(worker_args,['--worker','--state-index',str(current),'--digest',digest,'--gpu',str(gpu)])
                        try:
                            process=subprocess.Popen(cmd,cwd=BASE,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        except BaseException:log.close();raise
                        active[gpu]={'state':current,'process':process,'log':log,'destination':destination}
                        record_status('evaluating')
                finished=[]
                for gpu,row in active.items():
                    code=row['process'].poll()
                    if code is None:continue
                    row['log'].close();provider_links(row['destination'],ROUND);update_manifest(row['destination'])
                    if code:raise RuntimeError('Invalid worker at state '+str(row['state'])+'; see run.log')
                    evaluation=read(row['destination']/'evaluation.json')
                    assert (evaluation['evaluation_valid'] or evaluation.get('evaluation_status')=='initialization_invalid') and sha(BASE/'policy.py')==digest
                    completed.append(row['state'])
                    if evaluation.get('valid_episode') and not evaluation['safe_task_success']:failed.append(row['state'])
                    finished.append(gpu)
                for gpu in finished:del active[gpu]
                if finished:record_status('evaluating')
                if failed and not args.continue_after_failure and not active:break
                if pending or active:time.sleep(1)
        except BaseException as exc:
            error=repr(exc);raise
        finally:
            for row in active.values():
                stop_process(row['process']);row['log'].close()
            stop_process(services)
            temporary_providers.cleanup()
            write(ROUND/'status.json',{'status':'failed' if error else 'completed' if not pending else 'stopped_after_policy_failure',
                'error':error,'selected_states':states,'completed':sorted(completed),'policy_failed_states':sorted(failed),
                'pending_states':pending,'running_states':{},'current_state':None,'services_left_running':False})
            (ROUND/'.controller.json').unlink(missing_ok=True)


OFFICIAL_CRITERION = {'source':'official obstacle_avoidance L1 task3 BDDL; evaluated only by host','goal':'Both soup can and cream cheese in basket','policy_input':False}


def plan(args, resolution):
    return {'task':'put soup and cheese in basket','suite':'obstacle_avoidance_L1','task_id':3,
        'states':args.states if args.states is not None else DEFAULT_STATES,'development_states':DEV,
        'holdout_states':[i for i in range(50) if i not in DEV], 'official_state_count':50,
        'policy_sha256':sha(BASE/'policy.py'),'runtime_sha256':{name:sha(BASE/name) for name in RUNTIME_FILES},
        'action_budget':2000,'native_horizon_including_warmup':2005,
        'control_frequency_hz':20,'gpu':args.gpu,'sam_gpu':args.sam_gpu,'simulation_gpus':args.simulation_gpus or [args.gpu],'provider_ports':PORTS,'resolved_provider_plan':resolution,
        'output':str(ROUND/'development'),'planning_video':args.planning_video,'capture_videos':True,'full_recorder':True,'simulation_started':False,'official_criterion':OFFICIAL_CRITERION,
        'source_policy':'put_soup_and_cheese_in_basket/L1/rsi12/RSI12.py','provenance':'Global-local comparison: cached nominal full-arm route, short local full-arm replanning using RGB-D robust local polynomial smoothing, osculating-arc/linear prediction with empirical residual margins, tracked RGB-D holding confirmation, depth ROI recovery and joint-target local planning; no periodic motion assumption; same repaired basket and 2000-control budget.'}


def main():
    global ROUND
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-label', default='GLOBAL_LOCAL_V14')
    parser.add_argument('--planning-video', action='store_true', default=os.environ.get('CAP_SAVE_PLANNING_VIDEO','0')=='1', help='Save a second RGB-free planning video')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--stop', action='store_true')
    parser.add_argument('--check-initialization', action='store_true')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--sam-gpu', type=int, default=0)
    parser.add_argument('--simulation-gpus', nargs='+', type=int)
    parser.add_argument('--continue-after-failure', action='store_true')
    parser.add_argument('--states', nargs='+', type=int)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--state-index', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--digest', help=argparse.SUPPRESS)
    parser.add_argument('--preflight', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--native-check', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ['CAP_SAVE_PLANNING_VIDEO']='1' if args.planning_video else '0'
    if not args.run_label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_label):
        parser.error('Run label must contain only letters, digits, underscore or hyphen')
    ROUND=BASE/'series'/args.run_label
    if args.gpu < 0 or (args.states is not None and (len(set(args.states)) != len(args.states) or not set(args.states) <= set(range(50)))):
        parser.error('Choose nonnegative GPU and unique official state indices0–49')
    if args.plan and args.states is not None and not set(args.states) <= set(DEV):
        parser.error('Plan policy states must belong to frozen development10')
    if args.preflight:
        import cap_harness.run
        import safety_adapter
        import initialization
        import state_layout
        from cap_harness.runtime import _ProgramValidator
        from libero.libero.envs.bddl_utils import robosuite_parse_problem
        _ProgramValidator().visit(ast.parse((BASE/"policy.py").read_text()))
        metadata = safety_adapter.SafetyRegistry().resolve("obstacle_avoidance_L1", 3)
        assert metadata.task_name == 'put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket' and metadata.init_state_count == 50
        parsed = robosuite_parse_problem(str(metadata.bddl_path))
        assert metadata.task_id == 3
    elif args.native_check:
        initialization_check(args)
    elif args.status:
        status()
    elif args.stop:
        scoped_stop()
    elif args.worker:
        assert args.state_index in DEV
        worker(args)
    elif args.plan:
        source, resolution = preflight(args)
        print(json.dumps(plan(args, resolution), indent=2))
    elif args.check_initialization:
        extra = ['--native-check']
        if args.states is not None:
            extra += ['--states', *map(str,args.states)]
        subprocess.run(environment_command(args, extra), cwd=BASE, check=True)
    else:
        run(args)


if __name__ == '__main__':
    main()
