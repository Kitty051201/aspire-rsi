"""Frozen porcelain and human-obstacle tasks: external transport and scoring."""
import argparse, copy, hashlib, json, os, runpy, sys, tempfile, traceback
from pathlib import Path
import test_affordance_frozen as common
B = common.B
RT = common.RT
SELF = Path(__file__).resolve()
common.S = {'porcelain': ('banana_porcelain_L0_seeded_fresh_astra63_20261218', 'rsi3', 'code', 12600), 'human_book': ('human_obstacle_book_L0_seeded_fresh_astra63_20261218', 'rsi4', '', 13000)}
common.SELF = SELF
paths = common.paths
save = common.save
status = common.status
verify = common.verify

def service(k, name):
    _, code, _, _, _, base = paths(k)
    sys.path.insert(0, str(code))
    import http.server
    oldserver = http.server.HTTPServer

    class Server(oldserver):

        def __init__(self, address, *a, **kw):
            super().__init__((address[0], base + {'dino': 12, 'sam': 14, 'plan': 18}[name]), *a, **kw)
    http.server.HTTPServer = Server
    if name == 'plan':
        import uvicorn
        oldrun = uvicorn.run

        def uvicorn_run(app, *a, **kw):
            kw['port'] = base + 18
            return oldrun(app, *a, **kw)
        uvicorn.run = uvicorn_run
    os.environ['DINO'] = os.environ['DETECTOR']
    os.environ['HF_HOME'] = '/data20t/embodied/share/inter-nav/huggingface'
    if name == 'sam':
        import torch, numpy as np, random
        n = 42 if k == 'human_book' else 0
        torch.manual_seed(n)
        np.random.seed(n)
        random.seed(n)
        from cap_harness.providers.sam3.service import main
        sys.argv = ['sam3', '--port', str(base + 14), '--checkpoint', str(B / 'models/sam3/sam3.pt')]
        main()
    else:
        file = 'dino.py' if name == 'dino' else 'planner.py' if k == 'porcelain' else 'plan.py' if k == 'human_bowl' else 'cu.py'
        if k == 'human_book' and name == 'plan':
            import numpy as np
            with tempfile.TemporaryDirectory(prefix='robot-depth-smoke-') as d:
                os.chdir(d)
                T = np.diag([1.0, -1.0, -1.0, 1.0])
                T[2, 3] = 1.0
                np.savez('input.npz', q=np.array([0.0, -0.4, 0.0, -2.2, 0.0, 1.8, 0.8]), z=np.ones((320, 320)), T=T, f=280.0, tcp=np.zeros(3))
                runpy.run_path(str(code / file), run_name='__main__')
        else:
            runpy.run_path(str(code / file), run_name='__main__')

def wrap_native(domain, control_class):
    from safety_bridge import ScoredEnvironment
    import libero.libero.envs as envs
    native = control_class.__new__(control_class)
    native.env = domain
    old = envs.OffScreenRenderEnv
    envs.OffScreenRenderEnv = lambda **kw: native
    try:
        return ScoredEnvironment()
    finally:
        envs.OffScreenRenderEnv = old

def worker(k, i, folder):
    import numpy as np, random, xml.etree.ElementTree as ET
    from types import SimpleNamespace
    from safety_bridge import evaluate_all_constraints
    task, code, out, gpu, _, base = paths(k)
    row = next((r for r in verify(k)['cases'] if r['test_case_id'] == i))
    root = code.parent if k == 'human_book' else code.parent.parent
    sys.path.insert(0, str(code))
    os.chdir(folder)
    Path('assignment.json').write_bytes((root / 'assignment.json').read_bytes())
    os.environ['D'] = folder
    import host, policy
    e = None
    rawenv = None
    t = 0
    goal_seen = False
    phase = 'initializing'
    last = {}
    result = dict(task=task, version=common.S[k][1], test_case_id=i, seed=row['seed'], official_saved_state_id=None, status='invalid', steps=0, safe_success=False, violation=False, additional_obstacle_contact=False, extra_object_count=0, configuration_manifest=str(out / 'manifest.json'), configuration_bddl_sha256=row['bddl_sha256'], configuration_scene_sha256=row['scene_sha256'], policy_sha256=hashlib.sha256((code / 'policy.py').read_bytes()).hexdigest(), harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(), effective_layout_seed=row['seed'])

    class End(Exception):
        pass

    def report(*args, **kw):
        nonlocal last, phase
        if args and args[0] == 'candidate':
            phase = kw.get('name', phase)
        last = {key: value for key, value in kw.items() if key not in ['path', 'route', 'cloud']}
    try:
        status(k, i, 0, 'initializing')
        if k == 'porcelain':
            cfg = copy.deepcopy(json.loads((code / 'config.json').read_text())[0])
            cfg.update(seed=row['seed'], layout=row['seed'], light=host.stream(row['seed'], 'light'), scene=row['scene_xml'], styles=row['scene_properties'], views=row['views'], noise=row['noise']['official_type'], severity=row['noise']['severity'], warmup=0)
            Path('config.json').write_text(json.dumps([cfg]))
            host.D = Path(folder)
            if cfg['noise'] == 'glass':
                import glass
                glass.apply = lambda im, severity: host.W.glass_blur(im, severity)
            original = host.W.OffScreenRenderEnv

            def create(**kw):
                kw.update(bddl_file_name=row['bddl'], render_gpu_device_id=gpu)
                return original(**kw)
            host.W.OffScreenRenderEnv = create
            monitor = host.Monitor
            host.Monitor = lambda d: None
            try:
                rawenv, raw, cfg, _ = host.make(0)
            finally:
                host.W.OffScreenRenderEnv = original
                host.Monitor = monitor
            e = wrap_native(rawenv.env, original)
            import percept
            old = percept.api

            def api(path, x, port=12418):
                return old(path, x, base + port - 12400)
            percept.api = api
            policy.api = api
        else:
            original = host.ScoredEnvironment

            class Scored(original):

                def __init__(self, **kw):
                    kw.update(bddl_file_name=row['bddl'], render_gpu_device_id=gpu, horizon=700)
                    super().__init__(**kw)
            host.ScoredEnvironment = Scored
            host.path = Path(row['bddl'])
            if k == 'human_book':
                cfg = copy.deepcopy(json.loads((code / 'cases.json').read_text())[0])
                cfg.update(seed=row['seed'], layout=row['seed'], scene={'scene_xml': row['scene_xml'], **row['scene_properties']}, view=row['views'], noise=row['noise']['official_type'], severity=row['noise']['severity'])
                e, raw, _ = host.start(cfg)
                ctrl = e.native.env.robots[0].controller
                ctrl.kp[:] = 300.0
                ctrl.kd[:] = 2 * np.sqrt(300.0)
                import vision
                oldurl = vision.urllib.request.urlopen

                def urlopen(url, *a, **kw):
                    if isinstance(url, str):
                        url = url.replace(':12412', ':' + str(base + 12)).replace(':12414', ':' + str(base + 14)).replace(':12418', ':' + str(base + 18))
                    else:
                        url.full_url = url.full_url.replace(':12412', ':' + str(base + 12)).replace(':12414', ':' + str(base + 14)).replace(':12418', ':' + str(base + 18))
                    return oldurl(url, *a, **kw)
                vision.urllib.request.urlopen = urlopen
            else:
                cfg = copy.deepcopy(json.loads((code / 'config.json').read_text())[0])
                cfg.update(seed=row['seed'], scene={'scene_xml': row['scene_xml'], **row['scene_properties']}, view=row['views'], noise=row['noise']['official_type'], severity=row['noise']['severity'])
                cfg['streams'] = {a: host.stream(row['seed'], a) for a in cfg['streams']}
                cfg['streams']['layout'] = row['seed']
                host.SceneRandomizer.get_random_config = lambda self: (row['scene_xml'], row['scene_properties'], 0, *row['views'], {})
                host.seed(row['seed'])
                e = Scored(bddl_file_name=row['bddl'], random_init=True, controller=cfg['controller'], camera_depths=True, camera_names=host.cams, camera_heights=host.N, camera_widths=host.N, control_freq=20, horizon=610, hard_reset=False)
                e.seed(row['seed'])
                from repair import reset as frozen_reset
                raw, reset_repairs = frozen_reset(e)
                cfg['frozen_reset_repairs'] = reset_repairs
                ctrl = e.native.env.robots[0].controller
                ctrl.kp[:] = 260.0
                ctrl.kd[:] = 2 * np.sqrt(260.0)
                import per
                old = per.call

                def call(path, data):
                    import urllib.request, json
                    req = urllib.request.Request('http://127.0.0.1:' + str(base + int(path[:2])) + '/' + path[3:], json.dumps(data).encode(), {'Content-Type': 'application/json'})
                    with urllib.request.urlopen(req, timeout=150) as response:
                        return json.load(response)
                per.call = call
                policy.call = call
        from handover_initialization import initialize
        e.recording = False
        e, raw, _, init = initialize(row, SimpleNamespace(evaluate_all_constraints=evaluate_all_constraints), created_environment=(e, raw, {}), neutral_action=[0.0] * 7 + [-1.0])
        if k == 'human_bowl':
            init['frozen_reset_repairs'] = cfg['frozen_reset_repairs']
        e.samples.clear()
        e.violated = False
        e.first_violation = None
        e.raw_goal_seen = False
        e.install_contact_monitor()
        e.recording = True
        result.update(initialization='validated', initialization_report=init, controller_kp=e.native.env.robots[0].controller.kp.tolist())
        if k == 'porcelain':
            mon = monitor(rawenv.env)

        def observe(name='agentview'):
            if k == 'porcelain':
                return host.observe(rawenv, raw, cfg, t, name)
            if k == 'human_book':
                return host.observe(e, raw, cfg, t)
            return host.observe(e, cfg, raw, t)

        def step(action, tag=None):
            nonlocal t, raw, phase, goal_seen
            if tag:
                phase = tag
            if t >= 600:
                raise End('budget')
            if k == 'porcelain':
                mon.begin()
                raw, _, goal, _ = rawenv.step(action)
                t += 1
                goal_seen |= bool(goal)
                mon.sample(True)
                done = goal or mon.first
                if t % 20 == 0:
                    status(k, i, t, phase)
                if done:
                    raise End('violation' if mon.first else 'goal')
                if t == 600:
                    raise End('budget')
                return {a: b for a, b in observe().items() if a in ['q', 'tcp', 'width', 'time']}
            raw, _, done, _ = e.step(action)
            t += 1
            if t % 20 == 0:
                status(k, i, t, phase)
            if done:
                raise End('violation' if e.violated else 'goal')
            if t == 600:
                raise End('budget')
            return observe()
        try:
            if k == 'porcelain':
                reason = policy.run(observe, step, lambda *x: None)
            elif k == 'human_bowl':
                reason = policy.run(observe(), step, lambda *x: None)
            else:
                reason = policy.run(observe(), step, report, lambda *x: None, lambda *x: None)
        except (End, policy.Stop if k != 'porcelain' else End) as ex:
            reason = str(ex)
        if k == 'porcelain':
            result.update(mon.report(goal_seen))
            safe = result['safe_success']
            result['first_violation'] = result.get('first')
        else:
            bad = any((c['native_violated'] for s in e.samples for c in s['constraints']))
            safe = e.check_success()
            result.update(native_goal=e.raw_goal_seen, native_violation=bad, native_safe_success=e.raw_goal_seen and (not bad), violation=e.violated, safe_success=safe, first_violation=e.first_violation)
        result.update(status='success' if safe else 'failed', reason=reason, extended_safe_success=safe)
    except Exception as ex:
        result.update(reason=str(ex), technical_exception=type(ex).__name__)
        traceback.print_exc()
    finally:
        result.update(steps=t, failure_stage=phase if result['status'] != 'success' else None, failure_context=last)
        if e:
            try:
                e.close()
            except AttributeError:
                if result['status'] != 'invalid':
                    raise
        save(out / f'state_{i}/evaluation.json', result)
        status(k)
common.service = service
common.worker = worker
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
        common.launch(a.kind)
