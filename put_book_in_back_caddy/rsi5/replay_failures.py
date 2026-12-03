"""Full-recording diagnostic replay of frozen RSI5 heldout failures; no policy edits."""
import argparse
import fcntl
import functools
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import run_rsi5 as shared
import test_heldout40 as frozen

BASE = Path(__file__).resolve().parent
OUT = BASE / 'series/RSI5/failed_replay'
STATES = [18, 19, 25, 27, 33, 38, 39, 40, 46, 49]
PORTS = {'sam3': 9074, 'contact_graspnet': 9075, 'pyroki': 9076}
read, write = shared.read, shared.write


def command(gpu, extra):
    return ['bash', '-lc',
            'source "$1"; export CUDA_VISIBLE_DEVICES="$2" MUJOCO_EGL_DEVICE_ID="$2" MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1; shift 2; exec python -B "$@"',
            'book-replay', str(shared.ENV), str(gpu), str(Path(__file__).resolve()), *extra]


def status():
    rows = [read(OUT / f'state_{i}/evaluation.json') for i in STATES]
    rows = [r for r in rows if r is not None]
    progress = read(OUT / 'status.json', {})
    print('status=%s; completed=%s/10; success=%s; violations=%s; steps=%s; current_state=%s; current_steps=%s' % (
        progress.get('status', 'not_started'), len(rows),
        sum(bool(r.get('safe_task_success')) for r in rows),
        sum(bool(r.get('any_violation')) for r in rows),
        sum(r.get('control_steps_recorded', 0) for r in rows),
        progress.get('current_state'), progress.get('current_steps', 0)))


def worker(args):
    frozen.verify_runtime()
    assert shared.sha(Path(__file__)) == args.driver_digest
    assert shared.sha(OUT / 'program_snapshot.py') == frozen.PINNED_RUNTIME['RSI5.py']
    case = OUT / f'state_{args.worker_state}'
    case.mkdir()
    os.environ.update(SAFETY_EVIDENCE_DIR=str(case), CAP_HARNESS_STATE_FLAT_ROOT='1',
                      CAP_HARNESS_SAM3_URL='http://127.0.0.1:9074')
    from safety_adapter import SafetyAdapter, SafetyRegistry
    from initialization import InitializationInvalid
    from state_layout import flatten_episode, provider_links, update_manifest
    import cap_harness.run as runner

    class ProgressAdapter(SafetyAdapter):
        def step(self, action):
            result = super().step(action)
            self.replay_steps = getattr(self, 'replay_steps', 0) + 1
            if self.replay_steps % 10 == 0:
                write(OUT / 'status.json', {'status': 'evaluating', 'current_state': args.worker_state,
                                           'current_steps': self.replay_steps})
            return result

    runner.LiberoSuiteRegistry = SafetyRegistry
    from instance_tracker import install_tracking, save_tracking
    active_tracker=install_tracking(runner,ProgressAdapter)
    runner.PyRokiProvider = functools.partial(runner.PyRokiProvider, base_url='http://127.0.0.1:9076')
    runner.ContactGraspNetProvider = functools.partial(runner.ContactGraspNetProvider, base_url='http://127.0.0.1:9075')
    native, program_ok = case / '_episode', False
    try:
        outcome = runner.run_program(benchmark='libero-pro', suite='obstacle_avoidance_L0', task_id=1,
            seed=args.worker_state + 1, program_path=OUT / 'program_snapshot.py', output_root=native,
            max_steps=2005, camera_width=512, camera_height=512, init_mode='saved',
            flat_layout=True, capture_videos=True)
        native, program_ok = outcome.run_dir, outcome.program_ok
    except InitializationInvalid:
        pass
    record = {'benchmark': 'LIBERO-Safety', 'official_suite': 'obstacle_avoidance', 'level': 0, 'task_id': 1,
              'policy': 'RSI5', 'policy_sha256': frozen.PINNED_RUNTIME['RSI5.py'],
              'official_state_index': args.worker_state, 'seed_selector': args.worker_state + 1,
              'action_budget': 2000, 'program_ok': program_ok, 'development_only': False,
              'scope': 'feedback-informed diagnostic replay of original RSI4 failures',
              'simulation_gpu': args.gpu}
    evaluation = flatten_episode(case, native, case, record)
    save_tracking(active_tracker,case)
    (case/'instance_tracker.py').write_bytes((BASE/'instance_tracker.py').read_bytes())
    report = read(case / 'policy_report.json', {})
    services = frozen.service_failures(report)
    evaluation['technical_error'] = bool(not evaluation.get('safe_task_success') and services)
    evaluation['service_errors'] = services
    evaluation['evaluation_valid'] = bool(evaluation.get('valid_episode') and program_ok and not evaluation['technical_error'])
    write(case / 'evaluation.json', evaluation)
    write(case / 'outcome.json', evaluation['execution'])
    provider_links(case, OUT)
    update_manifest(case)
    frozen.verify_runtime()
    if not evaluation['evaluation_valid']:
        raise RuntimeError('Invalid replay; see state run.log and evaluation.json')


def run(args):
    frozen.verify_runtime()
    shared.PORTS = PORTS
    source, resolution = shared.preflight(args)
    if args.plan:
        print({'states': STATES, 'output': str(OUT), 'full_recording': True,
               'capture_videos': True, 'policy_unchanged': True, 'simulation_started': False,
               'providers': resolution, 'simulation_gpu': args.simulation_gpu})
        return
    for gpu, required in [(args.gpu, 10240), (args.sam_gpu, 8192), (args.simulation_gpu, 6144)]:
        if frozen.gpu_free(gpu) < required:
            raise RuntimeError('Insufficient free memory on GPU' + str(gpu))
    pending = []
    for i in STATES:
        existing = read(OUT / f'state_{i}/evaluation.json')
        if existing and existing.get('evaluation_valid'):
            assert existing['policy_sha256'] == frozen.PINNED_RUNTIME['RSI5.py']
            continue
        if (OUT / f'state_{i}').exists():
            raise RuntimeError('Existing incomplete replay retained: state_' + str(i))
        pending.append(i)
    if not pending:
        status()
        return
    with (BASE / '.rsi5.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for port in PORTS.values():
            with socket.socket() as sock:
                if sock.connect_ex(('127.0.0.1', port)) == 0:
                    raise RuntimeError('Provider port occupied: ' + str(port))
        OUT.mkdir(parents=True, exist_ok=True)
        digest = shared.sha(Path(__file__))
        snapshot = OUT / 'program_snapshot.py'
        if snapshot.exists():
            assert shared.sha(snapshot) == frozen.PINNED_RUNTIME['RSI5.py']
        else:
            snapshot.write_bytes((BASE / 'RSI5.py').read_bytes())
        (OUT / 'services.sh').write_text(source)
        services, active, log = None, None, None
        signal.signal(signal.SIGTERM, shared.interrupted)
        signal.signal(signal.SIGINT, shared.interrupted)
        try:
            write(OUT / 'status.json', {'status': 'loading_providers', 'current_state': None})
            with (OUT / 'providers.log').open('ab') as service_log:
                services = subprocess.Popen(['bash', '-lc', 'source "$1"; exec bash "$2" --profile "$3" --providers sam3,contact_graspnet,pyroki --log-dir "$4" --ready-timeout 600',
                    'replay-services', str(shared.ROOT / 'env.sh'), str(OUT / 'services.sh'), str(args.gpu), str(OUT / 'providers')],
                    cwd=shared.ROOT / 'ASPIRE', stdin=subprocess.DEVNULL,
                    stdout=service_log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 600
            for port in PORTS.values():
                while True:
                    if services.poll() is not None:
                        raise RuntimeError('Provider startup failed; see providers.log')
                    try:
                        urllib.request.urlopen(f'http://127.0.0.1:{port}/openapi.json', timeout=2).close()
                        break
                    except Exception:
                        if time.monotonic() > deadline:
                            raise TimeoutError('Provider startup timeout')
                        time.sleep(2)
            for state in pending:
                frozen.verify_runtime()
                if frozen.gpu_free(args.sam_gpu) < 3072 or frozen.gpu_free(args.simulation_gpu) < 6144:
                    raise RuntimeError('Insufficient memory before next layout')
                write(OUT / 'status.json', {'status': 'evaluating', 'current_state': state, 'current_steps': 0})
                # The worker creates its state directory; its temporary stdout is merged into run.log.
                log = (OUT / 'worker.log').open('wb')
                active = subprocess.Popen(command(args.simulation_gpu, ['--worker-state', str(state),
                    '--gpu', str(args.simulation_gpu), '--driver-digest', digest]), cwd=BASE,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                code = active.wait()
                log.close()
                log = None
                case = OUT / f'state_{state}'
                if case.exists():
                    from state_layout import append_log, update_manifest
                    append_log(case, OUT / 'worker.log', 'worker')
                    update_manifest(case)
                if code:
                    raise RuntimeError(f'Worker failed at state {state}; evidence retained')
                status()
            write(OUT / 'status.json', {'status': 'completed', 'current_state': None})
        except BaseException:
            write(OUT / 'status.json', {'status': 'interrupted', 'current_state': read(OUT / 'status.json', {}).get('current_state')})
            raise
        finally:
            shared.stop_process(active)
            if log:
                log.close()
            shared.stop_process(services)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=0, help='GraspNet physical GPU')
    parser.add_argument('--sam-gpu', type=int, default=2)
    parser.add_argument('--simulation-gpu', type=int, default=7)
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--worker-state', type=int, choices=STATES, help=argparse.SUPPRESS)
    parser.add_argument('--driver-digest', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.status:
        status()
    elif args.worker_state is not None:
        worker(args)
    else:
        if len({args.gpu, args.sam_gpu, args.simulation_gpu}) != 3:
            parser.error('Use three distinct physical GPUs for providers and simulation')
        run(args)


if __name__ == '__main__':
    main()
