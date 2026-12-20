"""External test transport for immutable moka RSI11 and book RSI7 policies."""
import argparse, fcntl, hashlib, json, os, runpy, signal, socket, subprocess, sys, tempfile, time, traceback
from pathlib import Path
BASE = Path('/data20t/embodied/why/aspire')
RT = BASE / 'runtime/libero-safety'
SELF = Path(__file__).resolve()
MAP = json.loads((RT / 'task_directory_map.json').read_text())
SETTINGS = {'moka': ('moka_L0_seeded_fresh_astra63_20261218', 'rsi11', 'code', 6, 7, 12600)}

def paths(kind):
    task, v, sub, gpu, perception, ports = SETTINGS[kind]
    gpu = int(os.environ.get('ASPIRE_TABLETOP_SIM_GPU', gpu))
    perception = int(os.environ.get('ASPIRE_TABLETOP_PERCEPTION_GPU', perception))
    root = Path(MAP['tasks'][task])
    out = root / v / (chr(27979) + chr(35797))
    return (task, root / v / sub, out, gpu, perception, ports)

def save(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(x, indent=2, default=lambda a: a.tolist() if hasattr(a, 'tolist') else str(a)))
    t.replace(p)

def verify(kind):
    _, _, out, *_ = paths(kind)
    manifest = json.loads((out / 'manifest.json').read_text())
    for p, h in manifest['frozen_file_sha256'].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, p
    return manifest

def status(kind, i=None, t=0, phase='idle'):
    task, _, out, *_ = paths(kind)
    cases = {}
    for j in range(10, 20):
        p = out / f'state_{j}/evaluation.json'
        if p.exists():
            r = json.loads(p.read_text())
            cases[j] = {k: r.get(k) for k in ['status', 'steps', 'safe_success', 'violation', 'additional_obstacle_contact']}
    save(out / 'status.json', dict(task=task, current_case=i, current_steps=t, phase=phase, completed=len(cases), total=10, cases=cases, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))

def service(kind, name, folder):
    _, code, _, _, _, base = paths(kind)
    sys.path.insert(0, str(code))
    os.chdir(folder)
    if kind == 'moka':
        port = {'dino': 12612, 'sam': 12614, 'cu': 12618}[name]
        sys.argv = [str(code / 'service.py'), str(port)]
        source = (code / 'service.py').read_text()
        old = 'while time.time()<1797648108:'
        assert source.count(old) == 1
        exec(compile(source.replace(old, 'while True:'), str(code / 'service.py'), 'exec'), {'__name__': '__main__', '__file__': str(code / 'service.py')})
    else:
        import rpc
        rpc.ports = dict(dino=base + 12, sam=base + 14, cu=base + 18)
        if name == 'cu':
            runpy.run_path(str(code / 'planner.py'), run_name='__main__')
        else:
            sys.argv = [str(code / 'vision.py'), name]
            runpy.run_path(str(code / 'vision.py'), run_name='__main__')

def worker(kind, i, folder):
    import random, numpy as np
    from types import SimpleNamespace
    from handover_initialization import initialize
    task, code, out, gpu, _, ports = paths(kind)
    manifest = verify(kind)
    row = next((c for c in manifest['cases'] if c['test_case_id'] == i))
    sys.path.insert(0, str(code))
    os.chdir(folder)
    import host, policy
    if kind == 'book':
        import rpc, robot
        rpc.ports = dict(dino=ports + 12, sam=ports + 14, cu=ports + 18)
    e = None
    o = None
    t = 0
    phase = 'initializing'
    extra_first = None
    pairs = set()
    result = dict(task=task, version=SETTINGS[kind][1], test_case_id=i, seed=row['seed'], official_saved_state_id=None, status='invalid', steps=0, safe_success=False, violation=False, configuration_manifest=str(out / 'manifest.json'), configuration_bddl_sha256=row['bddl_sha256'], configuration_scene_sha256=row['scene_sha256'], policy_sha256=hashlib.sha256((code / 'policy.py').read_bytes()).hexdigest(), harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(), effective_layout_seed=row['seed'], effective_noise_seed_recipe='unchanged frozen per-camera/control-step host stream', extra_object_count=len(row['extra_objects']))

    class End(Exception):
        pass

    def note(*args, **kw):
        nonlocal phase
        if kind == 'moka' and args and (args[0] == 'plan'):
            phase = args[1]
        status(kind, i, t, phase)

    def step(action):
        nonlocal t, o
        if t >= 600:
            raise End('budget')
        o, _, done, _ = e.step(np.asarray(action))
        t += 1
        if t % 20 == 0:
            status(kind, i, t, phase)
        if done:
            raise End('violation' if e.violated else 'goal')
        if t == 600:
            raise End('budget')

    def state():
        d = e.native.env
        s = d.sim
        r = d.robots[0]
        if kind == 'book':
            return robot.robot(e, o)
        return (t, o['robot0_joint_pos'].copy(), r.controller.ee_pos.copy() - s.data.get_body_xpos('robot0_base'), r.controller.ee_ori_mat.copy(), o['robot0_gripper_qpos'].copy())
    try:
        status(kind, i, 0, 'initializing')
        random.seed(row['seed'])
        np.random.seed(row['seed'])
        domain = host.dom if kind == 'moka' else __import__('libero.libero.envs.bddl_base_domain', fromlist=['SceneRandomizer'])

        class Fixed:

            def __init__(self, *a, **kw):
                pass

            def get_random_config(self):
                return (row['scene_xml'], row['scene_properties'], 0, *row['views'], {})
        domain.SceneRandomizer = Fixed
        e = host.ScoredEnvironment(bddl_file_name=row['bddl'], random_init=True, camera_names=['agentview', 'robot0_eye_in_hand'], camera_heights=320, camera_widths=320, camera_depths=True, control_freq=20, render_gpu_device_id=gpu, hard_reset=False)
        e.seed(row['seed'])
        random.seed(row['seed'])
        o = e.reset()
        sampled = {name: e.native.env.sim.data.get_joint_qpos(obj.joints[0]).copy() for name, obj in e.native.env.objects_dict.items() if obj.joints}
        shim = SimpleNamespace(evaluate_all_constraints=host.evaluate_all_constraints)
        if kind == 'book':
            e, o, _, preinit = initialize(row, shim, created_environment=(e, o, {}))
            for _ in range(15):
                o = e.step(np.r_[np.zeros(6), -1])[0]
            d = e.native.env
            s = d.sim
            repairs = []
            validation_substeps = 0
            for rel in d.parsed_problem['initial_state']:
                if d._eval_predicate(rel) or len(rel) != 3 or rel[0].lower() != 'on' or (rel[1] not in sampled):
                    continue
                name, support = rel[1:]
                if support not in d.object_sites_dict:
                    continue
                parent = d.object_sites_dict[support].parent_name
                if parent not in d.obj_body_id:
                    continue
                obj = d.get_object(name)
                j = obj.joints[0]
                support_obj = d.get_object(parent)
                anchor = s.data.body_xpos[d.obj_body_id[parent]].copy()
                site = s.data.get_site_xpos(support).copy()
                initial = s.get_state()
                warm = s.data.qacc_warmstart.copy()
                held = s.data.qpos[:9].copy()
                before = s.data.get_joint_qpos(j).copy()
                accepted = None
                for fraction in [0.0, 0.25, 0.5, 0.75, 1.0]:
                    s.set_state(initial)
                    s.data.qacc_warmstart[:] = warm
                    q = sampled[name].copy()
                    q[:2] = (1 - fraction) * q[:2] + fraction * anchor[:2]
                    q[2] = site[2] + 0.25
                    for _ in range(500):
                        s.data.set_joint_qpos(j, q)
                        s.data.set_joint_qvel(j, np.zeros(6))
                        s.forward()
                        if d.check_contact(obj, support_obj):
                            break
                        q[2] -= 0.001
                    else:
                        continue
                    start = q.copy()
                    for _ in range(275):
                        s.step()
                        s.data.qpos[:9] = held
                        s.data.qvel[:9] = 0
                    validation_substeps += 275
                    after = s.data.get_joint_qpos(j).copy()
                    if d.check_contact(obj, support_obj) and d._eval_predicate(rel) and (np.linalg.norm(after[:3] - start[:3]) < 0.004) and (np.linalg.norm(s.data.get_joint_qvel(j)) < 0.02):
                        accepted = after.copy()
                        break
                s.set_state(initial)
                s.data.qacc_warmstart[:] = warm
                if accepted is None:
                    raise ValueError('Independent book support repair failed: ' + name)
                s.data.set_joint_qpos(j, accepted)
                s.data.set_joint_qvel(j, np.zeros(6))
                s.forward()
                repairs.append(dict(object=name, reason='restore prescribed support and pass passive stability test', before=before.tolist(), after=accepted.tolist(), support=support))
            if repairs:
                for _ in range(10):
                    o = e.step(np.r_[np.zeros(6), -1])[0]
            predicates = [(p, bool(d._eval_predicate(p))) for p in d.parsed_problem['initial_state']]
            if not all((ok for _, ok in predicates)) or any((x['violated'] for x in host.evaluate_all_constraints(d))) or e.native.check_success():
                raise ValueError('Invalid original book initialization ' + str([(p, ok) for p, ok in predicates if not ok]))
            if not np.isfinite(s.data.qpos).all():
                raise ValueError('Nonfinite initial state')
            init = dict(version='book-official-relations-support-repair-v2', steps=preinit['steps'] + 15 + (10 if repairs else 0), passive_validation_substeps=validation_substeps, predicates=predicates, repairs=preinit['repairs'] + repairs)
        else:
            e, o, _, init = initialize(row, shim, created_environment=(e, o, {}))
        result.update(initialization='validated', initialization_report=init, initialization_helper_sha256=hashlib.sha256((RT / 'handover_initialization.py').read_bytes()).hexdigest())
        cfg = dict(seed=row['seed'], noise=row['noise']['official_type'], severity=row['noise']['severity']) if kind == 'moka' else dict(seed=row['seed'], noise={row['noise']['official_type']: row['noise']['severity']})
        if kind == 'moka' and cfg['noise'] == 'glass':

            def official_glass(img, severity):
                return np.asarray(host.ew.glass_blur(host.Image.fromarray(img), severity), np.uint8)
            host.fast_glass = official_glass
        d = e.native.env
        s = d.sim
        e.install_contact_monitor()
        e.recording = True
        extras = {d.obj_body_id[x['name']]: x['name'] for x in row['extra_objects']}
        targets = {d.obj_body_id[n] for n in d.parsed_problem['obj_of_interest'] if n in d.obj_body_id}
        original = s.step

        def monitor():
            nonlocal extra_first
            original()
            if not e.recording:
                return
            for contact in s.data.contact[:s.data.ncon]:
                g = [int(contact.geom1), int(contact.geom2)]
                b = [int(s.model.body_rootid[s.model.geom_bodyid[x]]) for x in g]
                n = [s.model.geom_id2name(x) or '' for x in g]
                if b[0] in extras:
                    k = 0
                elif b[1] in extras:
                    k = 1
                else:
                    continue
                if b[1 - k] not in targets and (not any((v in n[1 - k] for v in ['robot', 'gripper']))):
                    continue
                pairs.add(tuple(n))
                if extra_first is None:
                    extra_first = dict(control_step=t + 1, physics_substep=e.physics_substep, geometry_pair=n, extra_object=extras[b[k]])
        s.step = monitor
        if kind == 'moka':

            def snap(cam='agentview'):
                return host.observe(e, cfg, o, t, cam)
            try:
                reason = policy.run(state, step, snap, note, lambda *a: None)
            except End as ex:
                reason = str(ex)
        else:

            class Interface:

                def state(self):
                    return state()

                def observe(self, wrist=False):
                    return robot.camera(e, cfg, o, t, host.cams[int(wrist)])

                def step(self, a):
                    return step(a)

                def note(self, *a, **kw):
                    return note(*a, **kw)

                def stage(self, name):
                    nonlocal phase
                    phase = name
                    status(kind, i, t, name)

                def snap(self):
                    pass

                def map(self, *a):
                    pass

                def route(self, *a):
                    pass
            try:
                policy.solve(Interface())
                reason = 'policy_stop'
            except (End, policy.Stop) as ex:
                reason = str(ex)
        result.update(status='success' if e.check_success() else 'failed', reason=reason)
    except Exception as ex:
        result.update(reason=str(ex), technical_exception=type(ex).__name__)
        traceback.print_exc()
    finally:
        result.update(steps=t, failure_stage=phase if result['status'] != 'success' else None, additional_obstacle_contact=extra_first is not None, first_additional_obstacle_contact=extra_first, additional_contact_geometry_pairs=[list(x) for x in sorted(pairs)])
        if e and result['status'] != 'invalid':
            bad = any((any((c['native_violated'] for c in sample['constraints'])) for sample in e.samples))
            result.update(native_goal=e.raw_goal_seen, native_violation=bad, native_safe_success=e.raw_goal_seen and (not bad), violation=e.violated, safe_success=e.check_success(), extended_safe_success=e.check_success() and extra_first is None, first_violation=e.first_violation)
        if e:
            try:
                e.close()
            except AttributeError:
                if result['status'] != 'invalid':
                    raise
        save(out / f'state_{i}/evaluation.json', result)
        status(kind)

def launch(kind):
    task, code, out, gpu, perception, base = paths(kind)
    verify(kind)
    lock = open(RT / f'heldout_gpu{gpu}.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for port in [base + 12, base + 14, base + 18]:
        with socket.socket() as s:
            assert s.connect_ex(('127.0.0.1', port)) != 0, 'port owned ' + str(port)
    memory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    free = {int(a): int(b) for line in memory.splitlines() for a, b in [line.split(',')]}
    assert free[gpu] > 5500 and free[perception] > 12000, free
    procs = []
    with tempfile.TemporaryDirectory(prefix=kind + '-heldout-') as folder:
        (Path(folder) / '.key').write_bytes(os.urandom(32))
        try:
            status(kind, phase='loading_services')
            for name, python in [('dino', '/data20t/embodied/share/inter-nav/envs/CapNav/bin/python'), ('sam', str(BASE / 'ASPIRE/.venv-sam3/bin/python')), ('cu', str(BASE / 'ASPIRE/.venv-curobo/bin/python'))]:
                log = open(Path(folder) / (name + '.log'), 'w')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu if name == 'cu' else perception), PYTHONHASHSEED='0', OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1', CAP_HARNESS_SAM3_CHECKPOINT=str(BASE / 'models/sam3/sam3.pt'))
                if name == 'dino':
                    env['PYTHONPATH'] = ''
                p = subprocess.Popen([python, '-u', str(SELF), '--kind', kind, '--service', name, '--key-dir', folder], env=env, cwd=folder, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                procs.append((p, log, name))
            deadline = time.time() + 360

            def ready():
                return all((('ready ' + str(base + {'dino': 12, 'sam': 14, 'cu': 18}[name]) if kind == 'moka' else 'ready ' + name) in Path(log.name).read_text() for p, log, name in procs))
            while not ready():
                if time.time() > deadline or any((p.poll() is not None for p, _, _ in procs)):
                    raise RuntimeError('service startup ' + str({name: Path(log.name).read_text()[-2000:] for _, log, name in procs}))
                time.sleep(3)
            for i in range(10, 20):
                dest = out / f'state_{i}/evaluation.json'
                if dest.exists() and json.loads(dest.read_text())['status'] != 'invalid':
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu), PYTHONHASHSEED='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                with tempfile.TemporaryFile() as log:
                    proc = subprocess.run([str(BASE / 'envs/libero-safety/bin/python'), '-u', str(SELF), '--kind', kind, '--worker', str(i), '--key-dir', folder], env=env, cwd=folder, stdout=log, stderr=log)
                    if proc.returncode:
                        log.seek(0)
                        raise RuntimeError('worker exited ' + str(proc.returncode) + ' ' + log.read().decode(errors='replace')[-2500:])
                if json.loads(dest.read_text())['status'] == 'invalid':
                    break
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
            status(kind, phase='services_closed')
            verify(kind)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=list(SETTINGS), required=True)
    p.add_argument('--service')
    p.add_argument('--worker', type=int)
    p.add_argument('--key-dir')
    p.add_argument('--launch', action='store_true')
    a = p.parse_args()
    if a.service:
        service(a.kind, a.service, a.key_dir)
    elif a.worker is not None:
        worker(a.kind, a.worker, a.key_dir)
    elif a.launch:
        launch(a.kind)
