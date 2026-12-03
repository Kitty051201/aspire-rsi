"""Manual RSI11 development runner. --plan/--status never launch providers or episodes."""
import argparse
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
ROOT = BASE.parent.parent
ROUND = BASE/'复测'
DEV = list(range(10))
REPRO = [40,41,42]
DEFAULT_STATES = REPRO
PORTS = {'sam3':8884,'contact_graspnet':8885,'pyroki':8886}
ENV = ROOT/'runtime/libero-safety/environment.sh'
RUNTIME_FILES = ['RSI11.py','run_rsi11.py','safety_adapter.py','initialization.py','state_layout.py','retest_failures.py']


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
        print('No active RSI11 controller.')
        return
    command = (proc/'cmdline').read_bytes()
    start = (proc/'stat').read_text().split()[21]
    arguments = command.split(b'\0')
    absolute = str(BASE/'retest_failures.py').encode() in arguments
    relative = b'retest_failures.py' in arguments and (proc/'cwd').resolve() == BASE.resolve()
    if not (absolute or relative) or start != control['start_ticks']:
        raise RuntimeError('Controller identity mismatch; no process stopped')
    os.kill(pid, signal.SIGTERM)
    print('Requested RSI11 shutdown; controller cleans up its private worker/providers.')


def service_script(gpu):
    source = (ROOT/'ASPIRE/scripts/supervise_services.sh').read_text()
    old = 'REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"'
    assert source.count(old) == 1
    source = source.replace(old, 'REPO_ROOT="'+str(ROOT/'ASPIRE')+'"')
    old = 'profile = environments.load_profile(profile_name, repo)'
    assert source.count(old) == 1
    source = source.replace(old, 'profile = environments.load_profile("why-rtx4090", repo)\nprofile["gpus"] = {name:int(profile_name) for name in profile["gpus"]}\nprofile["ports"] = '+repr(PORTS))
    # Execute the exact embedded resolver without the surrounding service shell.
    embedded = source.split("<<'PY'\n", 1)[1].split('\nPY\n', 1)[0]
    result = subprocess.run([str(ROOT/'envs/libero-safety/bin/python'),'-B','-',str(ROOT/'ASPIRE'),str(gpu),','.join(PORTS)],
        input=embedded, text=True, capture_output=True, env={**os.environ,'PYTHONPATH':str(ROOT/'ASPIRE/src')}, check=True)
    rows = [line.split('|') for line in result.stdout.strip().splitlines()]
    assert len(rows) == 3 and {row[0] for row in rows} == set(PORTS), result.stdout
    for row in rows:
        assert int(row[3]) == PORTS[row[0]]
        assert row[4] == '' or int(row[4]) == gpu
        assert (ROOT/'ASPIRE'/row[1]/'bin/python').is_file()
    subprocess.run(['bash','-n'], input=source, text=True, check=True)
    return source, rows


def environment_command(args, extra):
    return ['bash','-lc','source "$1"; export CUDA_VISIBLE_DEVICES="$2" MUJOCO_EGL_DEVICE_ID="$2" MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1; shift 2; exec python -B "$@"',
        'bowl-RSI11',str(ENV),str(args.gpu),str(BASE/'retest_failures.py'),*extra]


def preflight(args):
    for name in RUNTIME_FILES:
        ast.parse((BASE/name).read_text(), filename=name)
    subprocess.run(environment_command(args, ['--preflight']), check=True, cwd=BASE)
    return service_script(args.gpu)


def initialization_check(args):
    import tempfile
    from safety_adapter import SafetyRegistry, SafetyAdapter
    from initialization import InitializationInvalid
    selected = args.states if args.states is not None else DEFAULT_STATES
    registry = SafetyRegistry()
    metadata = registry.resolve('obstacle_avoidance_L0', 0)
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
    destination = ROUND/f'state_{args.state_index}'
    destination.mkdir(parents=True, exist_ok=True)
    os.environ.update(SAFETY_EVIDENCE_DIR=str(destination), CAP_HARNESS_STATE_FLAT_ROOT='1', CAP_HARNESS_SAM3_URL='http://127.0.0.1:8884')
    runner.LiberoSuiteRegistry, runner.LiberoAdapter = SafetyRegistry, SafetyAdapter
    runner.PyRokiProvider = functools.partial(runner.PyRokiProvider, base_url='http://127.0.0.1:8886')
    runner.ContactGraspNetProvider = functools.partial(runner.ContactGraspNetProvider, base_url='http://127.0.0.1:8885')
    snapshot = ROUND/'program_snapshot.py'
    assert sha(snapshot) == args.digest
    try:
        outcome = runner.run_program(benchmark='libero-pro', suite='obstacle_avoidance_L0', task_id=0,
            seed=args.state_index+1, program_path=snapshot, output_root=destination/'_episode', max_steps=2005,
            camera_width=512, camera_height=512, init_mode='saved', flat_layout=True, capture_videos=True)
        native_directory, program_ok = outcome.run_dir, outcome.program_ok
    except InitializationInvalid:
        native_directory, program_ok = destination/'_episode', False
    record = {'benchmark':'LIBERO-Safety','official_suite':'obstacle_avoidance','level':0,'task_id':0,
        'policy':'RSI11','policy_sha256':args.digest,'official_state_index':args.state_index,'seed_selector':args.state_index+1,
        'action_budget':2000,'program_ok':program_ok,'development_only':False,'diagnostic_reproduction':True}
    evaluation = flatten_episode(destination, native_directory, destination, record)
    write(destination/'outcome.json', evaluation['execution'])
    update_manifest(destination)
    if evaluation.get('evaluation_status') == 'initialization_invalid' or evaluation.get('valid_episode') is not True or not program_ok:
        raise RuntimeError('Invalid initialization or program execution; evidence retained at '+str(destination))


def status():
    print(json.dumps(read(ROUND/'status.json', {'status':'not_started','development_states':DEV}), indent=2))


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
    if not set(states) <= set(REPRO):
        raise RuntimeError('Only diagnostic states40-42 may be replayed by this runner')
    source, resolution = preflight(args)
    digest = sha(BASE/'RSI11.py')
    if any(not unstarted_directory(ROUND/f'state_{index}') for index in states):
        raise RuntimeError('Selected state already has episode artifacts; existing results are never overwritten')
    ROUND.mkdir(parents=True, exist_ok=True)
    with (BASE/'.rsi11.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for port in PORTS.values():
            with socket.socket() as connection:
                if connection.connect_ex(('127.0.0.1', port)) == 0:
                    raise RuntimeError('Private provider port occupied: '+str(port))
        script = ROUND/'services.sh'
        script.write_text(source)
        snapshot = ROUND/'program_snapshot.py'
        if snapshot.exists():
            assert sha(snapshot) == digest, 'Frozen RSI11 differs from source'
        else:
            shutil.copyfile(BASE/'RSI11.py', snapshot)
        write(ROUND/'plan.json', plan(args, resolution))
        write(ROUND/'.controller.json', {'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21]})
        services = trial = None
        error = None
        completed = []
        current = None
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        try:
            write(ROUND/'status.json', {'status':'loading_providers','selected_states':states,'completed':completed})
            with (ROUND/'providers.log').open('ab') as log:
                services = subprocess.Popen(['bash','-lc','source "$1"; exec bash "$2" --profile "$3" --providers sam3,contact_graspnet,pyroki --log-dir "$4" --ready-timeout 600',
                    'bowl-providers',str(ROOT/'env.sh'),str(script),str(args.gpu),str(ROUND/'providers')],
                    cwd=ROOT/'ASPIRE', stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic()+600
            for port in PORTS.values():
                while True:
                    if services.poll() is not None:
                        raise RuntimeError('Provider startup failed; see providers.log')
                    try:
                        urllib.request.urlopen(f'http://127.0.0.1:{port}/openapi.json', timeout=2).close()
                        break
                    except Exception:
                        if time.monotonic() > deadline:
                            raise TimeoutError('Provider readiness timeout')
                        time.sleep(2)
            from state_layout import provider_links, update_manifest
            for current in states:
                destination = ROUND/f'state_{current}'
                destination.mkdir(parents=True, exist_ok=True)
                write(ROUND/'status.json', {'status':'evaluating','selected_states':states,'completed':completed,'current_state':current})
                with (destination/'run.log').open('ab') as log:
                    trial = subprocess.Popen(environment_command(args, ['--worker','--state-index',str(current),'--digest',digest]),
                        cwd=BASE, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    code = trial.wait()
                stop_process(trial)
                provider_links(destination, ROUND)
                update_manifest(destination)
                if code:
                    raise RuntimeError('Worker failed at state '+str(current)+'; see run.log')
                assert sha(BASE/'RSI11.py') == digest
                completed.append(current)
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            stop_process(trial)
            stop_process(services)
            write(ROUND/'status.json', {'status':'failed' if error else 'completed','error':error,
                'selected_states':states,'completed':completed,'current_state':current,'services_left_running':False})
            (ROUND/'.controller.json').unlink(missing_ok=True)


def plan(args, resolution):
    return {'task':'pick the black bowl on the stove and place it on the plate','suite':'obstacle_avoidance_L0','task_id':0,
        'states':args.states if args.states is not None else DEFAULT_STATES,'development_states':DEV,
        'holdout_states':[i for i in range(50) if i not in DEV], 'official_state_count':50,
        'policy_sha256':sha(BASE/'RSI11.py'),'runtime_sha256':{name:sha(BASE/name) for name in RUNTIME_FILES},
        'action_budget':2000,'native_horizon_including_warmup':2005,
        'control_frequency_hz':20,'gpu':args.gpu,'provider_ports':PORTS,'resolved_provider_plan':resolution,
        'output':str(ROUND/'development'),'capture_videos':True,'full_recorder':True,'simulation_started':False,
        'provenance':'Candidate RSI11 adapted from public helper/tool architecture; not a claimed released ASPIRE baseline'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--stop', action='store_true')
    parser.add_argument('--check-initialization', action='store_true')
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--states', nargs='+', type=int)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--state-index', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--digest', help=argparse.SUPPRESS)
    parser.add_argument('--preflight', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--native-check', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.gpu < 0 or (args.states is not None and (len(set(args.states)) != len(args.states) or not set(args.states) <= set(range(50)))):
        parser.error('Choose nonnegative GPU and unique official state indices0–49')
    if args.plan and args.states is not None and not set(args.states) <= set(REPRO):
        parser.error('Plan states must belong to diagnostic states40-42')
    if args.preflight:
        import cap_harness.run
        import safety_adapter
        import initialization
        import state_layout
    elif args.native_check:
        initialization_check(args)
    elif args.status:
        status()
    elif args.stop:
        scoped_stop()
    elif args.worker:
        assert args.state_index in REPRO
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
