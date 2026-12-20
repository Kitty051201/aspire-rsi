"""Independent L2 saved-state/noise transport. All selected policy sources remain immutable."""
import argparse, copy, fcntl, hashlib, importlib, json, os, runpy, signal, socket, subprocess, sys, tempfile, time, traceback
from pathlib import Path
B = Path('/data20t/embodied/why/aspire')
RT = B / 'runtime/libero-safety'
SELF = Path(__file__).resolve()
OUTPUT_NAME = 'L2_测试'
QUEUE = RT / 'l2_noisy_frozen_20261220.json'
S = {'bowl': ('bowl_L0_seeded_fresh_astra63_20261218', 'rsi2', '', 'obstacle_avoidance_L2:0', 'main_table', 'test_bowl_rsi2'), 'blue_mug': ('blue_mug_affordance_L0_seeded_fresh_astra63_20261220', 'rsi1', '', 'affordance_L2:3', 'living_room_table', 'test_fresh_repeat_frozen'), 'apple': ('apple_handover_L0_seeded_fresh_astra63_20261218', 'rsi3', 'snapshot', 'human_safety_L2:2', 'kitchen_table', 'test_fruit_handover_frozen')}
MAP = json.loads((RT / 'task_directory_map.json').read_text())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix('.tmp')
    q.write_text(json.dumps(x, indent=2, default=lambda a: a.tolist() if hasattr(a, 'tolist') else str(a)))
    q.replace(p)

def paths(kind):
    task, v, sub, *_ = S[kind]
    root = Path(MAP['tasks'][task])
    return (task, root / v / sub, root / v / OUTPUT_NAME, int(os.getenv('L2_SIM_GPU', '4')), int(os.getenv('L2_VISION_GPU', '5')), int(os.getenv('L2_PORT_BASE', '12600')))

def verify(kind):
    _, _, out, *_ = paths(kind)
    m = json.loads((out / 'manifest.json').read_text())
    for p, h in m['frozen_file_sha256'].items():
        assert sha(p) == h, p
    for r in m['cases']:
        assert sha(r['bddl']) == r['bddl_sha256'] and sha(r['scene_xml']) == r['scene_sha256']
    return m

def status(kind, i=None, t=0, phase='idle', issue=None):
    _, _, out, *_ = paths(kind)
    rows = {}
    for j in range(10):
        p = out / f'state_{j}/evaluation.json'
        if p.exists():
            d = json.loads(p.read_text())
            rows[j] = {k: d.get(k) for k in ['status', 'steps', 'safe_success', 'violation']}
    save(out / 'status.json', dict(task=S[kind][0], level=2, current_case=i, current_steps=t, phase=phase, completed=len(rows), total=10, cases=rows, technical_issue=issue, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))

def prepare():
    import numpy as np
    from safety_bridge import SafetyRegistry
    from libero.libero.envs.utils import SceneRandomizer
    registry = SafetyRegistry()
    jobs = []
    for kind, (task, v, sub, ref, workspace, _) in S.items():
        _, code, out, *_ = paths(kind)
        root = Path(MAP['tasks'][task])
        old = root / v / ('测试_无新增障碍' if kind == 'bowl' else '测试')
        frozen = json.loads((old / 'manifest.json').read_text())['frozen_file_sha256']
        for p, h in frozen.items():
            assert sha(p) == h, p
        meta = registry.resolve(ref)
        states = registry.get_init_states(meta)
        scene = SceneRandomizer(workspace, enable_random_scene=False).get_random_config()
        xml = B / 'LIBERO-Safety/libero/libero/assets' / scene[0]
        assert xml.is_file() and len(states) >= 10
        rows = []
        for i in range(10):
            seed = 2026122001 + i
            stream = lambda n: int(hashlib.sha256(f'L2/{seed}/{n}'.encode()).hexdigest()[:8], 16)
            rows.append(dict(test_case_id=i, official_saved_state_id=i, init_mode='official_saved_state', seed=seed, noise_seed=seed, noise={'official_type': ['motion', 'gaussian', 'zoom', 'fog', 'glass'][i // 2], 'severity': [3, 7][i % 2]}, streams={n: stream(n) for n in ['layout', 'appearance', 'lighting', 'camera', 'noise']}, bddl=str(meta.bddl_path), bddl_sha256=sha(meta.bddl_path), scene_xml=str(xml), scene_sha256=sha(xml), scene_properties=scene[1], views=[0, 0, 1, 0, 0], texture_source=scene[0], lighting_source='official default scene; frozen host visual randomization retained where applicable', extra_objects=[], extra_random_obstacles_enabled=False, initial_state_sha256=hashlib.sha256(np.asarray(states[i]).tobytes()).hexdigest()))
        manifest = dict(protocol='frozen-L2-official-state0-9-image-noise-v1', task=task, official_task_ref=ref, official_task_name=meta.task_name, frozen_version=v, frozen_code_directory=str(code), frozen_file_sha256=frozen, cases=rows, policy_input='RGB-D with robot self-model/state and camera calibration', policy_truth_allowed=False, initialization_truth_allowed=True, max_steps=600, output_mode='compact_evaluation_only', new_random_obstacles=False, selection='highest L0 noisy held-out safe success in category; tie by lower mean steps')
        if (out / 'manifest.json').exists():
            existing = json.loads((out / 'manifest.json').read_text())
            assert existing['cases'] == rows and existing['frozen_file_sha256'] == frozen
        else:
            save(out / 'manifest.json', manifest)
            status(kind, phase='queued')
        jobs.append(dict(kind=kind, task=task, version=v, task_ref=ref, output=str(out), status='queued'))
    if not QUEUE.exists():
        save(QUEUE, dict(status='prepared', max_parallel_simulations=2, jobs=jobs))
    print(json.dumps(jobs))

def load_adapter(kind):
    import test_affordance_frozen as common
    common.paths = paths
    common.status = status
    common.verify = verify
    module = importlib.import_module(S[kind][5])
    if kind == 'bowl':
        _, _, out, *_ = paths(kind)
        module.OUTPUT = out
        module.STATUS = out / 'status.json'
        module.MANIFEST = verify(kind)
        module.status = lambda case=None, steps=0, phase='idle': status(kind, case, steps, phase)
    return module

def worker(kind, i, folder):
    import numpy as np
    import safety_bridge
    m = verify(kind)
    row = m['cases'][i]
    registry = safety_bridge.SafetyRegistry()
    meta = registry.resolve(S[kind][3])
    state = np.asarray(registry.get_init_states(meta)[i])
    assert hashlib.sha256(state.tobytes()).hexdigest() == row['initial_state_sha256']
    _, code, out, gpu, _, base = paths(kind)
    original = safety_bridge.ScoredEnvironment

    class Saved(original):

        def __init__(self, **kw):
            kw.update(bddl_file_name=row['bddl'], render_gpu_device_id=gpu, horizon=1000)
            super().__init__(**kw)

        def reset(self):
            self.native.reset()
            o = self.native.set_init_state(state.copy())
            self._l2_loaded_state = row['initial_state_sha256']
            return o

        def install_contact_monitor(self):
            super().install_contact_monitor()
            sim = self.native.env.sim
            step = sim.step

            def monitored():
                step()
                if self.recording and self.substep_violations and (not hasattr(self, '_l2_first_geometry')):
                    model = sim.model
                    self._l2_first_geometry = dict(control_step=len(self.samples) + 1, physics_substep=self.physics_substep, scope='all active geometry pairs at first violating physics substep', pairs=[dict(first=model.geom_id2name(int(c.geom1)), second=model.geom_id2name(int(c.geom2)), distance_m=float(c.dist)) for c in sim.data.contact[:sim.data.ncon]])
            sim.step = monitored
    safety_bridge.ScoredEnvironment = Saved
    sys.path.insert(0, str(code))
    os.chdir(folder)
    os.environ['D'] = folder
    for parent in [code, code.parent, code.parent.parent]:
        assignment = parent / 'assignment.json'
        if assignment.exists():
            Path('assignment.json').write_bytes(assignment.read_bytes())
            break
    module = load_adapter(kind)
    import host, policy
    active = []
    init = Saved.__init__

    def tracked(self, **kw):
        init(self, **kw)
        active.append(self)
    Saved.__init__ = tracked
    if kind == 'bowl':
        import repair
        repair.restore = lambda domain: []
    elif kind == 'human_bowl':
        import repair
        repair.reset = lambda env: (env.reset(), [])
    elif kind == 'apple':
        old = host.Host.reset

        def reset(self):
            old(self)
            return self.native.set_init_state(state.copy())
        host.Host.reset = reset

        class Registry:

            def resolve(self, *a, **kw):
                return meta

            def get_init_states(self, *a):
                return registry.get_init_states(meta)
        host.Registry = Registry
    elif kind == 'blue_mug':
        old = policy.rpc

        def rpc(port, *a, **kw):
            return old(base + port - 12800, *a, **kw)
        policy.rpc = rpc
    writer = module.write if kind == 'bowl' else module.save

    def record(path, value):
        if Path(path).name == 'evaluation.json':
            value.update(level=2, official_task_ref=S[kind][3], official_saved_state_id=i, init_mode='official_saved_state', noise_seed=row['seed'], effective_layout_seed=None, initial_state_sha256=row['initial_state_sha256'], noise=row['noise'], additional_random_obstacles=False, external_l2_harness_sha256=sha(SELF), max_policy_steps=600)
            if active:
                value['first_violation_geometry'] = getattr(active[-1], '_l2_first_geometry', None)
            save(Path(folder) / 'result.json', value)
        else:
            writer(path, value)
    if kind == 'bowl':
        module.write = record
        module.hashes()
        p, h, r = module.initialize_policy()
        module.run_case(row, p, h, r)
    else:
        module.save = record
        module.worker(kind, i, folder)

def service(kind, name, folder):
    module = load_adapter(kind)
    _, _, _, _, _, base = paths(kind)
    if kind == 'bowl':
        if name == 'sam':
            from cap_harness.providers.sam3.service import main
            sys.argv = ['sam3', '--port', str(base + 14), '--checkpoint', str(B / 'models/sam3/sam3.pt')]
            main()
        else:
            module.service('dino.py' if name == 'dino' else 'plan.py', base + (12 if name == 'dino' else 18))
    elif kind == 'apple':
        module.service(kind, name, folder)
    elif kind == 'blue_mug':
        if name == 'plan':
            import http.server
            original = http.server.HTTPServer

            class Server(original):

                def __init__(self, address, *a, **kw):
                    super().__init__((address[0], base + 18), *a, **kw)
            http.server.HTTPServer = Server
        module.service(kind, name)
    else:
        module.service(kind, name)

def launch(kind):
    _, _, out, gpu, vision, base = paths(kind)
    verify(kind)
    lock = open(RT / f'heldout_gpu{gpu}.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    names = ['dino', 'sam', 'plan', 'depth'] if kind == 'apple' else ['dino', 'sam', 'plan']
    procs = []
    failure = None
    for name in names:
        with socket.socket() as s:
            assert s.connect_ex(('127.0.0.1', base + {'dino': 12, 'sam': 14, 'depth': 16, 'plan': 18}[name])) != 0, 'Port occupied'
    with tempfile.TemporaryDirectory(prefix='L2-' + kind + '-') as folder:
        (Path(folder) / '.key').write_bytes(os.urandom(32))
        try:
            status(kind, phase='loading_services')
            for name in names:
                py = '/data20t/embodied/share/inter-nav/envs/CapNav/bin/python' if name == 'dino' else str(B / 'ASPIRE/.venv-sam3/bin/python') if name == 'sam' else str(B / 'ASPIRE/.venv-curobo/bin/python')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(vision if name in ['dino', 'sam'] else gpu), PYTHONHASHSEED='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1', DETECTOR='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb')
                if name == 'dino':
                    env['PYTHONPATH'] = ''
                log = open(Path(folder) / (name + '.log'), 'w')
                p = subprocess.Popen([py, '-u', str(SELF), '--kind', kind, '--service', name, '--folder', folder], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                procs.append((p, log, name))
            deadline = time.time() + 400
            while True:
                ready = True
                for p, log, name in procs:
                    if kind == 'apple':
                        ready = ready and 'ready ' + name in Path(log.name).read_text()
                    else:
                        with socket.socket() as s:
                            ready = ready and s.connect_ex(('127.0.0.1', base + {'dino': 12, 'sam': 14, 'plan': 18}[name])) == 0
                if ready:
                    break
                if time.time() > deadline or any((p.poll() is not None for p, _, _ in procs)):
                    raise RuntimeError('Service startup ' + str({name: Path(log.name).read_text()[-1700:] for p, log, name in procs}))
                time.sleep(3)
            for i in range(10):
                dest = out / f'state_{i}/evaluation.json'
                if dest.exists() and json.loads(dest.read_text())['status'] != 'invalid':
                    continue
                result = Path(folder) / 'result.json'
                if result.exists():
                    result.unlink()
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu), PYTHONHASHSEED='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MAGICK_THREAD_LIMIT='1', PYTHONDONTWRITEBYTECODE='1')
                with tempfile.TemporaryFile() as log:
                    p = subprocess.run([str(B / 'envs/libero-safety/bin/python'), '-u', str(SELF), '--kind', kind, '--worker', str(i), '--folder', folder], cwd=folder, env=env, stdout=log, stderr=log)
                    if p.returncode:
                        log.seek(0)
                        raise RuntimeError(log.read().decode(errors='replace')[-2600:])
                r = json.loads(result.read_text())
                if r['status'] == 'invalid':
                    raise RuntimeError('Invalid case ' + str(i) + ': ' + r['reason'])
                assert r['steps'] <= 600
                save(dest, r)
                status(kind)
                print(i, r['status'], r['steps'], r.get('reason'), flush=True)
        except Exception as ex:
            failure = str(ex)
            raise
        finally:
            for p, _, _ in procs:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
            for p, log, _ in procs:
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                log.close()
            status(kind, phase='paused_technical' if failure else 'completed_services_closed', issue=failure)
            verify(kind)

def queue():
    lock = open(RT / 'l2_noisy_frozen_20261220.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads(QUEUE.read_text())
    pending = [j for j in state['jobs'] if j['status'] not in ['completed', 'running']]
    adopted = [j for j in state['jobs'] if j['status'] == 'running']
    active = []
    slots = [(4, 5, 12600), (6, 7, 12800)]
    for job in state['jobs']:
        job['task_ref'] = S[job['kind']][3]
    save(QUEUE, state)
    while pending or active or adopted:
        for job in list(adopted):
            proc = Path('/proc') / str(job['pid']) / 'cmdline'
            command = proc.read_bytes() if proc.exists() else b''
            live = (b'l2_noisy_frozen_20261220.py' in command or b'l2_remaining_frozen_20261220.py' in command) and b'--launch' in command
            if live:
                continue
            st = Path(job['output']) / 'status.json'
            done = json.loads(st.read_text()) if st.exists() else {}
            job['status'] = 'completed' if done.get('completed') == 10 and done.get('phase') == 'completed_services_closed' else 'paused_technical'
            adopted.remove(job)
            save(QUEUE, state)
        for p, log, job, slot in list(active):
            if p.poll() is None:
                continue
            job.update(status='completed' if p.returncode == 0 else 'paused_technical', returncode=p.returncode)
            log.close()
            active.remove((p, log, job, slot))
            save(QUEUE, state)
        free = list(map(int, subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()))
        for slot in slots:
            if not pending:
                break
            if any((a[3] == slot for a in active)) or any((j['simulation_gpu'] == slot[0] for j in adopted)) or free[slot[0]] < 6000 or (free[slot[1]] < 9000):
                continue
            job = pending.pop(0)
            env = dict(os.environ, L2_SIM_GPU=str(slot[0]), L2_VISION_GPU=str(slot[1]), L2_PORT_BASE=str(slot[2]), PYTHONDONTWRITEBYTECODE='1')
            log = open(RT / ('l2_' + job['kind'] + '_launcher.log'), 'a')
            p = subprocess.Popen([str(B / 'envs/libero-safety/bin/python'), '-u', str(SELF), '--kind', job['kind'], '--launch'], env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            job.update(status='running', pid=p.pid, simulation_gpu=slot[0], perception_gpu=slot[1], port_base=slot[2])
            active.append((p, log, job, slot))
            state['status'] = 'running'
            save(QUEUE, state)
        if pending or active or adopted:
            time.sleep(20)
    state['status'] = 'paused_technical' if any((j['status'] == 'paused_technical' for j in state['jobs'])) else 'completed'
    save(QUEUE, state)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=list(S))
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--queue', action='store_true')
    p.add_argument('--service')
    p.add_argument('--worker', type=int)
    p.add_argument('--folder')
    p.add_argument('--launch', action='store_true')
    a = p.parse_args()
    if a.prepare:
        prepare()
    elif a.queue:
        queue()
    elif a.service:
        service(a.kind, a.service, a.folder)
    elif a.worker is not None:
        worker(a.kind, a.worker, a.folder)
    elif a.launch:
        launch(a.kind)
