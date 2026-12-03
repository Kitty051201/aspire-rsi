"""Manual RSI22_2 fixed18 evaluation: fixed diagnostic layouts informed by previous evaluations; no agent updates during testing."""
import argparse
import fcntl
import functools
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

BASE = Path('/data20t/embodied/why/aspire/put_soup_and_cheese_in_basket/rsi22.2')
ROOT = BASE.parent.parent
SOURCE_GROUPS = {
    'unseen10': [1, 6, 14, 15, 31, 40, 43, 45, 46, 49],
    'unseen10b': [2, 3, 8, 10, 23, 30, 33, 34, 42, 44],
    'remaining20': [4, 5, 11, 13, 16, 17, 18, 19, 20, 21, 24, 26, 27, 28, 32, 36, 37, 39, 47, 48],
}
PREVIOUS_FAILURES = [4,10,11,18,31,42,44,45]
ADDITIONAL = [1,2,3,5,6,8,13,14,15,16]
DEVELOPMENT = [0,41,35,22,7,29,25,12,9,38]
FAILURES = PREVIOUS_FAILURES + ADDITIONAL
assert len(set(FAILURES))==18 and not set(FAILURES)&set(DEVELOPMENT)
SOURCE_POLICY_SHA = '3659574aef81af462ebf110e76f9e5837779c2bb0c2ab0bf839a19dea1ebfbb4'
PORTS = [8334, 8335, 8336, 8338]

spec = importlib.util.spec_from_file_location('frozen_test_helpers', BASE/'test_helpers.py')
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
helpers.POLICY = BASE/"RSI22_2.py"
helpers.EXPECTED_SHA = '749cdfa0df51f48a4a6bc24bf4c3abe9061a0d0ea4b7b807bc94e6c31a7957f6'
load, write, sha, stop = helpers.load, helpers.write, helpers.sha, helpers.stop
RUNTIME_HASHES = {'RSI22_2.py': '749cdfa0df51f48a4a6bc24bf4c3abe9061a0d0ea4b7b807bc94e6c31a7957f6', 'rsi22_2_runtime.py': '63b3bca72b6677af9601329b9232e80e0254e46e1a5ec3adf355c9d08654f9df', 'rsi22_2_curobo_service.py': '2771712ff86972079045756d29fd034f35327511118cc1e27a97f39678b083d5', 'held_geometry.py': 'b67423153d0599b34bf0e0336f3dae01bdd5b9656a0c4c270b0a10c0cf1c4b36', 'panda_collision.yml': '2c946668f0965f04870baa36f68a979917e6725ec9b4449fa222054b65bfcb13', 'collision_model.json': '2ec13bd8d96ddcf036a5923c3d1746a05f8867d9efccd51df7699875dcdfea01', 'safety_bridge.py': '728fb2997fff761957a7e4358f645dcd0ce8dacb7b7950eee05859ac18e4f53b', 'support_adapter.py': '943ec5d0fb8aaf150ad638d4995bbee3f61498feffb502dcd15c6f4b1e94f48f', 'initialization_support.py': 'a1969bc4f3e720e9b129b6a4f8188e59ce0f157c8b68e70a6b2d27e584fcb1fb', 'safety_artifacts.py': '281964130be11e19519fb3170a6103b9547e0c319b4fb125bad55615c045188f', 'state_layout.py': 'ecc2aacae091f311eca16c47cba31924f331854abd86288a2fc18e20e7d7a5de', 'test_helpers.py': '6ba8ff1944fb157297baa13b6077d81f3db74470336507d55536581a21184256'}

def verify_runtime():
    for name,digest in RUNTIME_HASHES.items():
        assert sha(BASE/name)==digest, 'Frozen RSI22_2 runtime changed: '+name



def build_service_script(destination):
    helpers.service_script(destination)
    source = destination.read_text()
    for old, new in [('8314','8334'),('8315','8335'),('8316','8336'),('8318','8338')]:
        source = source.replace(old, new)
    original = '    spec = topo["providers"][name]'
    assert source.count(original) == 1
    source = source.replace(original, '    spec = dict(topo["providers"][name])\n    if name == "curobo": spec["module"] = "rsi22_2_curobo_service"')
    source = source.replace('set -euo pipefail', 'set -euo pipefail\nexport PYTHONPATH="'+str(BASE)+':'+str(ROOT/'ASPIRE/src')+'"\nexport CAP_HARNESS_CUROBO_PANDA_CONFIG="'+str(BASE/'panda_collision.yml')+'"\nexport CAP_HARNESS_CUROBO_DISABLE_COLLISION=0')
    # Propagate embedded topology-resolution failures instead of launching a partial stack.
    assert 'readarray -t PLAN < <(' in source
    source = source.replace('readarray -t PLAN < <(', 'PLAN_TEXT=$(')
    source = source.replace(')\n[[ "${#PLAN[@]}"', ')\nreadarray -t PLAN <<< "$PLAN_TEXT"\n[[ "${#PLAN[@]}"', 1)
    destination.write_text(source)


def source_results():
    return {state: {'evaluation': str(BASE.parent/'rsi21/series/RSI21/evaluation18'/f'state_{state}/evaluation.json')}
            for state in FAILURES}


def identity(state, sources):
    return {**helpers.metadata('evaluation18', state),
            'scope': 'User-directed safety-aware RSI22_2 fixed18 diagnostic evaluation; not a fresh heldout claim',
            'source_evaluation': sources[state]['evaluation'],
            'provider_ports': {'sam3':8334,'contact_graspnet':8335,'pyroki':8336,'curobo':8338},
            'policy': 'RSI22_2',
            'policy_change': 'RSI22_2 full-arm cuRobo planning with calibrated broad-palm collision spheres; protected bottle/white-box scene only; measured joint-gated playback, 20mm public-scene padding, direct whole-arm alternative transport heights; public held-object swept-envelope checks; global2000 only',
            'source_policy_sha256': SOURCE_POLICY_SHA,
            'selection_frozen_before_rollouts': False,
            'selection_rule': 'Previously failed8 plus ten predeclared non-development layouts; no policy updates during evaluation',
            'recording_mode': 'full; same recorder and video settings as RSI20 development',
            'development_only_protocol': False}


def worker(args):
    helpers.check_policy()
    verify_runtime()
    sources = source_results()
    destination = args.output/f'state_{args.state_index}'
    assert not destination.exists(), 'Never overwrite a replay'
    evidence = args.output/f'state_{args.state_index}_safety'
    assert not evidence.exists()
    snapshot = args.output/'program_snapshot.py'
    assert sha(snapshot) == helpers.EXPECTED_SHA
    sys.path.insert(0, str(BASE))
    os.environ.update(SAFETY_SUPPORTED_FIXTURES=str(BASE/'supported_states/fixtures.json'),
                     SAFETY_EVIDENCE_DIR=str(evidence), CAP_HARNESS_STATE_FLAT_ROOT='1',
                     CAP_HARNESS_SAM3_URL='http://127.0.0.1:8334',
                     CAP_HARNESS_CUROBO_URL='http://127.0.0.1:8338')
    from rsi22_2_runtime import FullArmApi
    from safety_bridge import SafetyRegistry
    from support_adapter import SupportedSafetyAdapter
    from state_layout import flatten_episode, update_manifest
    import cap_harness.run as runner
    runner.CapApi = FullArmApi
    runner.LiberoSuiteRegistry = SafetyRegistry
    runner.LiberoAdapter = SupportedSafetyAdapter
    runner.PyRokiProvider = functools.partial(runner.PyRokiProvider, base_url='http://127.0.0.1:8336')
    runner.ContactGraspNetProvider = functools.partial(runner.ContactGraspNetProvider, base_url='http://127.0.0.1:8335')
    # Keep the original recorder: keyframes, segmentation overlays, traces and both videos.
    outcome = runner.run_program(benchmark='libero-pro', suite='obstacle_avoidance_L0', task_id=3,
        seed=args.state_index+1, program_path=snapshot, output_root=destination,
        max_steps=2005, camera_width=512, camera_height=512, init_mode='saved',
        flat_layout=True, capture_videos=True)
    record = {**identity(args.state_index, sources), 'benchmark': 'LIBERO-Safety',
              'official_suite': 'obstacle_avoidance', 'level': 0, 'task_id': 3,
              'program_ok': outcome.program_ok}
    evaluation = flatten_episode(destination, outcome.run_dir, evidence, record)
    initial = evaluation['initialization']
    assert initial['init_state_index'] == args.state_index
    assert initial['warmup_control_steps'] == 5
    assert initial['initial_validation_status']['status'] == 'PASSED'
    assert sha(destination/'policy.py') == helpers.EXPECTED_SHA
    write(destination/'outcome.json', evaluation['execution'])
    update_manifest(destination)
    print(json.dumps({'state': args.state_index, 'safe_success': evaluation['safe_task_success'],
                      'violation': evaluation['any_violation'], 'directory': str(destination)}), flush=True)


def rows(output):
    result = []
    for state in FAILURES:
        path = output/f'state_{state}/evaluation.json'
        if not path.exists():
            continue
        value = load(path)
        result.append({'state': state, 'valid': value.get('valid_episode'),
                       'safe_success': value.get('safe_task_success'),
                       'violation': value.get('any_violation'),
                       'steps': value.get('control_steps_recorded'), 'error': value.get('error')})
    return result


def save_status(output, phase, current=None, services=False, error=None):
    cases = rows(output)
    valid = [row for row in cases if row['valid'] is True]
    write(output/'status.json', {'status': phase, 'finished': len(valid), 'total': len(FAILURES),
        'successes': sum(bool(row['safe_success']) for row in valid),
        'violations': sum(bool(row['violation']) for row in valid), 'current_state': current,
        'services_left_running': services, 'cases': cases, 'error': error, 'updated_at_unix': time.time()})


def status(output):
    path = output/'status.json'
    if not path.exists():
        print('Not started. Selected states:', FAILURES)
    else:
        x = load(path)
        print(f"{x['status']} | finished {x['finished']}/{x['total']} | success {x['successes']} | violations {x['violations']} | current {x['current_state']} | services running {x['services_left_running']}")
        for row in x['cases']:
            print(json.dumps(row))
        if x['error']:
            print('ERROR:', x['error'])


def execute(args, sources):
    helpers.check_policy()
    verify_runtime()
    output = args.output
    pending = []
    for state in args.states:
        destination = output/f'state_{state}'
        if destination.exists():
            score_path = destination/'evaluation.json'
            score = load(score_path) if score_path.exists() else {}
            if score.get('valid_episode') is True and score.get('policy_sha256') == helpers.EXPECTED_SHA:
                continue
            raise RuntimeError('Incomplete replay retained at '+str(destination)+'; choose a new --name to retry')
        pending.append(state)
    if not pending:
        status(output)
        return
    if (output/'providers').exists():
        raise RuntimeError('Previous provider logs retained; choose a new --name, such as evaluation18_repeat1')
    # A process-held lock prevents duplicate launch; it is released even after a crash.
    with (BASE/'.evaluation18.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for port in PORTS:
            with socket.socket() as connection:
                if connection.connect_ex(('127.0.0.1', port)) == 0:
                    raise RuntimeError('Provider port occupied: '+str(port)+'; no other process was stopped')
        output.mkdir(parents=True, exist_ok=True)
        snapshot = output/'program_snapshot.py'
        if snapshot.exists():
            assert sha(snapshot) == helpers.EXPECTED_SHA
        else:
            shutil.copyfile(helpers.POLICY, snapshot)
        snapshot.chmod(0o444)
        runner_copy = output/'replay_runner.py'
        if runner_copy.exists():
            assert sha(runner_copy) == sha(__file__), 'Replay runner changed; choose a new --name'
        else:
            shutil.copyfile(__file__, runner_copy)
        write(output/'plan.json', {'states': FAILURES, 'policy_sha256': helpers.EXPECTED_SHA,
            'action_budget': 2000, 'native_horizon_including_warmup': 2005, 'gpu': args.gpu,
            'previous_failures': PREVIOUS_FAILURES, 'additional_non_development': ADDITIONAL,
            'source_results': {str(state): sources[state] for state in FAILURES},
            'artifacts': 'Full native recorder, videos, provider logs, policy report, observations and trace',
            'claim': 'User-guided RSI22_2 diagnostic comparison, not independent unseen evaluation'})
        services = trial = None
        error = None
        signal.signal(signal.SIGTERM, helpers.interrupted)
        signal.signal(signal.SIGINT, helpers.interrupted)
        try:
            save_status(output, 'loading_providers')
            with tempfile.TemporaryDirectory(prefix='.replay_services_', dir=BASE) as temporary:
                script = Path(temporary)/'services.sh'
                build_service_script(script)
                environment = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
                for name in ['PYTHONPATH', 'VIRTUAL_ENV']:
                    environment.pop(name, None)
                with (output/'providers.log').open('ab') as log:
                    services = subprocess.Popen(['bash', '-lc',
                        'source "$1"; exec bash "$2" --profile "$3" --providers sam3,contact_graspnet,pyroki,curobo --log-dir "$4" --ready-timeout 600',
                        'replay-services', str(ROOT/'env.sh'), str(script), str(args.gpu), str(output/'providers')],
                        cwd=ROOT/'ASPIRE', env=environment, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                save_status(output, 'loading_providers', services=True)
                deadline = time.monotonic()+600
                for port in PORTS:
                    while True:
                        if services.poll() is not None:
                            raise RuntimeError('Provider startup failed; see '+str(output/'providers.log'))
                        try:
                            urllib.request.urlopen(f'http://127.0.0.1:{port}/openapi.json', timeout=2).close()
                            break
                        except Exception:
                            if time.monotonic() > deadline:
                                raise TimeoutError('Provider readiness timeout')
                            time.sleep(2)
                sys.path.insert(0, str(BASE))
                from state_layout import append_log, provider_links, update_manifest
                for state in pending:
                    save_status(output, 'evaluating', state, True)
                    log_path = output/f'.state_{state}.worker.log'
                    destination = output/f'state_{state}'
                    try:
                        with log_path.open('wb') as log:
                            trial = subprocess.Popen(['bash', '-lc',
                                'source "$1"; export CUDA_VISIBLE_DEVICES="$2" MUJOCO_EGL_DEVICE_ID="$2" PYTHONDONTWRITEBYTECODE=1; shift 2; exec python -B "$@"',
                                'replay-worker', str(ROOT/'runtime/libero-safety/environment.sh'), str(args.gpu),
                                str(runner_copy), '--worker', '--state-index', str(state),
                                '--name', args.name], cwd=ROOT/'ASPIRE', stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                            code = trial.wait(timeout=2400)
                        if code:
                            raise RuntimeError(f'state {state} infrastructure error; see its run.log')
                    finally:
                        stop(trial)
                        destination.mkdir(parents=True, exist_ok=True)
                        append_log(destination, log_path, 'simulation worker')
                        provider_links(destination, output)
                        update_manifest(destination)
                    assert sha(helpers.POLICY) == helpers.EXPECTED_SHA
                    with (output/'run.log').open('a') as log:
                        log.write(f'state {state} completed; see state_{state}/evaluation.json\n')
                    save_status(output, 'evaluating', state, True)
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            stop(trial)
            stop(services)
            complete = sum(row['valid'] is True for row in rows(output)) == len(FAILURES)
            save_status(output, 'failed' if error else ('completed' if complete else 'batch_completed'), error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=2)
    parser.add_argument('--states', nargs='+', type=int, default=FAILURES)
    parser.add_argument('--name', default='evaluation18')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--state-index', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not re.fullmatch(r'evaluation18(?:_[A-Za-z0-9]+)*', args.name):
        parser.error('--name must be evaluation18 or that prefix plus an underscore suffix')
    if args.gpu < 0 or len(set(args.states)) != len(args.states) or not set(args.states) <= set(FAILURES):
        parser.error('Choose a nonnegative GPU and unique failed state indices: '+str(FAILURES))
    args.output = BASE/'series/RSI22_2'/args.name
    if args.status:
        status(args.output)
        return
    helpers.check_policy()
    verify_runtime()
    sources = source_results()
    if args.worker:
        assert args.state_index in FAILURES
        worker(args)
    elif args.plan:
        print(json.dumps({'states': args.states, 'gpu': args.gpu, 'policy_sha256': helpers.EXPECTED_SHA,
            'action_budget': 2000, 'output': str(args.output), 'capture_videos': True,
            'full_recorder': True, 'simulation_started': False}, indent=2))
    else:
        execute(args, sources)


if __name__ == '__main__':
    main()
