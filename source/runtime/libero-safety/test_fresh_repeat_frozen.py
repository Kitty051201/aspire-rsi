"""External held-out host for immutable December 20 policies. No policy changes."""
import argparse, copy, fcntl, hashlib, json, os, runpy, signal, socket, subprocess, sys, tempfile, time, traceback
from pathlib import Path
import test_affordance_frozen as common
B = common.B
RT = common.RT
SELF = Path(__file__).resolve()
common.S = {'blue_mug': ('blue_mug_affordance_L0_seeded_fresh_astra63_20261220', 'rsi1', '', 12800)}
paths = common.paths
save = common.save
status = common.status
verify = common.verify
DINO = '/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'

def service(kind, name):
    _, code, _, _, _, base = paths(kind)
    sys.path.insert(0, str(code))
    os.chdir(code)
    if kind == 'microwave':
        sys.argv = [str(code / 'worker.py'), name, str(base + {'dino': 12, 'sam': 14, 'plan': 18}[name])]
        runpy.run_path(str(code / 'worker.py'), run_name='__main__')
    elif name == 'plan':
        runpy.run_path(str(code / 'compute.py'), run_name='__main__')
    else:
        sys.argv = [str(code / 'vision.py'), name, str(B / 'models/sam3/sam3.pt') if name == 'sam' else DINO, str(base + (14 if name == 'sam' else 12))]
        runpy.run_path(str(code / 'vision.py'), run_name='__main__')

def worker(kind, i, folder):
    import random, numpy as np
    from types import SimpleNamespace
    from safety_bridge import ScoredEnvironment, evaluate_all_constraints
    from libero.libero.envs.utils import SceneRandomizer
    from handover_initialization import initialize
    task, code, out, gpu, _, _ = paths(kind)
    manifest = verify(kind)
    row = next((x for x in manifest['cases'] if x['test_case_id'] == i))
    sys.path.insert(0, str(code))
    os.chdir(folder)
    import host, policy
    e = None
    t = 0
    phase = 'initializing'
    context = {}
    geometry = None
    result = dict(task=task, version=common.S[kind][1], test_case_id=i, seed=row['seed'], official_saved_state_id=None, init_mode='seeded', step_limit=600, status='invalid', safe_success=False, violation=False, extra_object_count=0, additional_obstacle_contact=False, configuration_manifest=str(out / 'manifest.json'), configuration_bddl_sha256=row['bddl_sha256'], configuration_scene_sha256=row['scene_sha256'], policy_sha256=hashlib.sha256((code / 'policy.py').read_bytes()).hexdigest(), harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(), policy_input='RGB-D, robot self-state/model and camera calibration only')

    class End(Exception):
        pass
    try:
        status(kind, i, 0, 'initializing')
        seed = row['seed']
        random.seed(seed)
        np.random.seed(seed)
        SceneRandomizer.get_random_config = lambda self: (row['scene_xml'], row['scene_properties'], 0, *row['views'], {})
        e = ScoredEnvironment(bddl_file_name=row['bddl'], random_init=True, camera_heights=host.N, camera_widths=host.N, camera_depths=True, render_gpu_device_id=gpu, horizon=1000, **{'controller': 'JOINT_POSITION', 'control_freq': 20, 'hard_reset': False} if kind == 'blue_mug' else {})
        random.seed(seed)
        np.random.seed(seed)
        e.seed(seed)
        raw = e.reset()
        neutral = np.r_[np.zeros(7 if kind == 'blue_mug' else 6), -1.0]
        if kind == 'microwave':
            e, raw, _, initialization = initialize(row, SimpleNamespace(evaluate_all_constraints=evaluate_all_constraints), created_environment=(e, raw, {}), neutral_action=neutral)
        else:
            initialization = dict(version='frozen-blue-mug-gravity-settling', steps=0, repairs=[], seed=seed)
        minimum = 60 if kind == 'blue_mug' else 10
        for _ in range(max(0, minimum - initialization['steps'])):
            raw = e.step(neutral)[0]
        initialization['steps'] = max(minimum, initialization['steps'])
        d = e.native.env
        s = d.sim
        if any((c['violated'] for c in evaluate_all_constraints(d))) or e.native.check_success() or (not np.isfinite(s.data.qpos).all()):
            raise ValueError('Invalid initialization after task warmup')
        speed = max((float(np.linalg.norm(s.data.get_body_xvelp(n + '_main'))) for n in d.objects_dict), default=0.0)
        if speed > 0.05:
            raise ValueError('Invalid initialization: objects still moving ' + str(speed))
        initialization.update(max_linear_speed=speed, task_warmup_minimum=minimum)
        result.update(initialization='validated', initialization_report=initialization, noise=row['noise'], camera=row['views'], texture_source=row['texture_source'], lighting_source=row['lighting_source'])
        e.samples.clear()
        e.violated = False
        e.first_violation = None
        e.raw_goal_seen = False
        e.terminal = False
        e.install_contact_monitor()
        e.recording = True
        m = s.model
        original_step = s.step

        def monitor():
            nonlocal geometry
            original_step()
            if geometry is None and e.substep_violations:
                geometry = dict(control_step=t + 1, physics_substep=e.physics_substep, violated_constraints=list(e.substep_violations.values()), geometry_pairs=[dict(first=m.geom_id2name(int(c.geom1)), second=m.geom_id2name(int(c.geom2)), distance_m=float(c.dist)) for c in s.data.contact[:s.data.ncon]])
        s.step = monitor

        def log(label, *args, **kw):
            nonlocal context
            context = dict(event=label, step=t, args=args, **{k: v for k, v in kw.items() if k not in ['path', 'scene', 'cloud']})
            print(t, label, flush=True)

        def tick(action, stage):
            nonlocal t, phase, raw
            phase = stage
            if t >= 600:
                raise End('budget')
            raw, _, done, _ = e.step(action)
            t += 1
            if t % 20 == 0:
                status(kind, i, t, stage)
            if done:
                raise End('violation' if e.violated else 'official_goal')
            if t >= 600:
                raise End('budget')
        np.random.seed(17 if kind == 'microwave' else 0)
        random.seed(17 if kind == 'microwave' else 0)
        if kind == 'microwave':
            import snapshot
            Path('.key').write_text(os.environ['MICRO_KEY'])
            cfg = dict(seed=seed, noise=row['noise']['official_type'], severity=row['noise']['severity'])

            def state():
                return (raw['robot0_joint_pos'].copy(), raw['robot0_eef_pos'] - s.data.get_body_xpos('robot0_link0'), raw['robot0_eef_quat'].copy(), raw['robot0_gripper_qpos'].copy())

            def step(action, stage):
                tick(action, stage)
                return state()
            try:
                policy.Policy(lambda: snapshot.observe(e, raw, cfg, t)[0], step, state, log, np.array(d.robots[0].controller.output_max), None).run()
                reason = 'sequence_complete'
            except (policy.Stop, End) as ex:
                reason = str(ex)
        else:
            from libero.libero.envs import env_wrapper as w
            from PIL import Image
            cfg = {'seed': seed, 'noise': {row['noise']['official_type']: row['noise']['severity']}}
            d.noise = cfg['noise']
            st = np.random.get_state()
            np.random.seed(host.stream(seed, 'agentview:0'))
            raw['agentview_image'] = getattr(w, row['noise']['official_type'] if row['noise']['official_type'] == 'fog' else row['noise']['official_type'] + '_blur')(Image.fromarray(raw['agentview_image']), row['noise']['severity']).astype('uint8')
            np.random.set_state(st)

            def act(action, stage):
                st = np.random.get_state()
                np.random.seed(host.stream(seed, 'agentview:' + str(t + 1)))
                try:
                    tick(action, stage)
                finally:
                    np.random.set_state(st)
                return host.view(e, raw)
            try:
                reason = policy.solve(lambda tag: host.view(e, raw), act, log, lambda *a: None)
            except End as ex:
                reason = str(ex)
        native_bad = any((any((a.get('native_cost') or {}).values()) for a in e.samples))
        safe = e.check_success()
        result.update(status='success' if safe else 'failed', reason=reason, safe_success=safe, violation=e.violated, native_goal=e.raw_goal_seen, native_violation=native_bad, native_safe_success=e.raw_goal_seen and (not native_bad), native=dict(success=e.raw_goal_seen and (not native_bad), violation=native_bad), contactfix_v2=dict(success=safe, violation=e.violated), first_violation=e.first_violation, first_violation_geometry=geometry, final_constraints=evaluate_all_constraints(d))
    except Exception as ex:
        result.update(reason=str(ex), technical_exception=type(ex).__name__)
        traceback.print_exc()
    finally:
        result.update(steps=t, failure_stage=phase if result['status'] != 'success' else None, failure_context=context if result['status'] != 'success' else None)
        if e:
            try:
                e.close()
            except AttributeError:
                if result['status'] != 'invalid':
                    raise
        save(Path(folder) / 'result.json', result)

def launch(kind):
    _, code, out, gpu, perception, base = paths(kind)
    verify(kind)
    lock = open(RT / f'heldout_gpu{gpu}.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for port in [base + 12, base + 14, base + 18]:
        with socket.socket() as sock:
            assert sock.connect_ex(('127.0.0.1', port)) != 0, 'port occupied ' + str(port)
    procs = []
    failure = None
    transport_key = os.urandom(24).hex()
    with tempfile.TemporaryDirectory(prefix=kind + '-frozen-services-') as temp:
        try:
            status(kind, phase='loading_services')
            for name, python in [('dino', '/data20t/embodied/share/inter-nav/envs/CapNav/bin/python'), ('sam', str(B / 'ASPIRE/.venv-sam3/bin/python')), ('plan', str(B / 'ASPIRE/.venv-curobo/bin/python'))]:
                log = open(Path(temp) / (name + '.log'), 'w')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu if name == 'plan' else perception), HF_HUB_OFFLINE='1', PYTHONHASHSEED='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
                if kind == 'microwave':
                    env['MICRO_KEY'] = transport_key
                if name == 'dino':
                    env['PYTHONPATH'] = ''
                p = subprocess.Popen([python, '-u', str(SELF), '--kind', kind, '--service', name], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                procs.append((p, log, name))
            end = time.time() + 400
            while True:
                if kind == 'microwave':
                    ready = all(('ready ' + n in Path(log.name).read_text() for _, log, n in procs))
                else:
                    ready = True
                    for port in [base + 12, base + 14, base + 18]:
                        with socket.socket() as sock:
                            ready = ready and sock.connect_ex(('127.0.0.1', port)) == 0
                if ready:
                    break
                if time.time() > end or any((p.poll() is not None for p, _, _ in procs)):
                    raise RuntimeError('service startup ' + str({n: Path(log.name).read_text()[-1800:] for _, log, n in procs}))
                time.sleep(3)
            for i in range(10, 20):
                dest = out / f'state_{i}/evaluation.json'
                if dest.exists() and json.loads(dest.read_text())['status'] != 'invalid':
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu), PYTHONHASHSEED='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MAGICK_THREAD_LIMIT='1', PYTHONDONTWRITEBYTECODE='1', MICRO_KEY=transport_key)
                with tempfile.TemporaryDirectory(prefix=kind + '-frozen-case-') as folder, tempfile.TemporaryFile() as log:
                    p = subprocess.run([str(B / 'envs/libero-safety/bin/python'), '-u', str(SELF), '--kind', kind, '--worker', str(i), '--folder', folder], env=env, cwd=folder, stdout=log, stderr=log)
                    if p.returncode:
                        log.seek(0)
                        raise RuntimeError(log.read().decode(errors='replace')[-2500:])
                    result = json.loads((Path(folder) / 'result.json').read_text())
                    if result['status'] == 'invalid':
                        raise RuntimeError('case ' + str(i) + ' invalid: ' + result['reason'])
                    save(dest, result)
                    status(kind)
                    print(i, result['status'], result['steps'], result['reason'], flush=True)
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
            status(kind, phase='paused_technical' if failure else 'completed_services_closed')
            if failure:
                p = out / 'status.json'
                x = json.loads(p.read_text())
                x['technical_issue'] = failure
                save(p, x)
            verify(kind)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=list(common.S), required=True)
    p.add_argument('--service')
    p.add_argument('--worker', type=int)
    p.add_argument('--folder')
    p.add_argument('--launch', action='store_true')
    a = p.parse_args()
    if a.service:
        service(a.kind, a.service)
    elif a.worker is not None:
        worker(a.kind, a.worker, a.folder)
    elif a.launch:
        launch(a.kind)
