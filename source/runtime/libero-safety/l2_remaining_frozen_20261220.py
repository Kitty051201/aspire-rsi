"""Official L2 definitions plus reproducible noise for the remaining frozen tasks."""
import argparse, hashlib, importlib, json, os, runpy, signal, socket, subprocess, sys, tempfile, time, traceback
from pathlib import Path
import l2_noisy_frozen_20261220 as base
B = base.B
RT = base.RT
SELF = Path(__file__).resolve()
PREREQUISITE = base.QUEUE
base.QUEUE = RT / 'l2_remaining_frozen_20261220.json'
base.SELF = SELF
base.S = {'moka': ('moka_L0_seeded_fresh_astra63_20261218', 'rsi11', 'code', 'obstacle_avoidance_L2:2', 'kitchen_table', 'test_tabletop_frozen'), 'cheese': ('cheese_L0_seeded_fresh_astra63_20261218', 'rsi6', 'program', 'obstacle_avoidance_L2:3', 'floor', 'test_cheese_rsi6'), 'lemon': ('lemon_affordance_L0_seeded_fresh_astra63_20261218', 'rsi1', 'code', 'affordance_L2:0', 'kitchen_table', 'test_affordance_frozen'), 'hammer': ('hammer_affordance_L0_seeded_fresh_astra63_20261218', 'rsi10', '', 'affordance_L2:1', 'living_room_table', 'test_affordance_frozen'), 'fork': ('fork_affordance_L0_seeded_fresh_astra63_20261218', 'rsi3', 'snapshot', 'affordance_L2:2', 'kitchen_table', 'test_remaining_affordance_frozen'), 'frypan': ('frypan_affordance_L0_seeded_fresh_astra63_20261218', 'rsi3', 'program', 'affordance_L2:4', 'kitchen_table', 'test_frypan_rsi3'), 'bowl_handover': ('bowl_handover_L0_seeded_fresh_astra63_20261218', 'rsi2', '', 'human_safety_L2:0', 'main_table', 'test_bowl_handover_rsi2'), 'banana': ('banana_handover_L0_seeded_fresh_astra63_20261218', 'rsi3', '', 'human_safety_L2:1', 'kitchen_table', 'test_fruit_handover_frozen'), 'soda': ('soda_handover_L0_seeded_fresh_astra63_20261218', 'rsi5', 'program', 'human_safety_L2:4', 'kitchen_table', 'test_soda_handover_rsi5'), 'porcelain': ('banana_porcelain_L0_seeded_fresh_astra63_20261218', 'rsi3', 'code', 'human_safety_L2:3', 'living_room_table', 'test_final_frozen'), 'human_book': ('human_obstacle_book_L0_seeded_fresh_astra63_20261218', 'rsi4', '', 'obstacle_avoidance_human_L2:1', 'study_table', 'test_final_frozen'), 'human_cheese': ('human_obstacle_cheese_L0_seeded_fresh_astra63_20261218', 'rsi6', 'code', 'obstacle_avoidance_human_L2:3', 'floor', 'test_human_cheese_frozen'), 'human_moka': ('human_obstacle_moka_L0_seeded_fresh_astra63_20261218', 'rsi8', 'code', 'obstacle_avoidance_human_L2:2', 'kitchen_table', 'test_human_moka_frozen'), 'human_microwave': ('human_obstacle_microwave_L0_seeded_fresh_astra63_20261218', 'rsi16', 'code', 'obstacle_avoidance_human_L2:4', 'kitchen_table', 'test_human_microwave_frozen')}
paths = base.paths
status = base.status
verify = base.verify
save = base.save

def remap_processes():
    """Only GPU assignment/script transport changes; inference and planning are intact."""
    old = subprocess.Popen
    kind = os.getenv('L2_KIND')
    gpu = os.getenv('L2_SIM_GPU', '4')
    vision = os.getenv('L2_VISION_GPU', '5')

    def popen(args, *a, **kw):
        if isinstance(args, (list, tuple)):
            args = list(args)
            env = dict(kw.get('env', os.environ))
            path = next((str(x) for x in args if str(x).endswith('.py')), '')
            if kind == 'cheese' and path.endswith('/policy.py'):
                idx = args.index(next((x for x in args if str(x) == path)))
                args[idx:idx + 1] = [str(SELF), '--policy-child', path]
                env['CUDA_VISIBLE_DEVICES'] = gpu
            elif env.get('CUDA_VISIBLE_DEVICES') in ['0', '1']:
                env['CUDA_VISIBLE_DEVICES'] = vision if env['CUDA_VISIBLE_DEVICES'] == '1' else gpu
            kw['env'] = env
        return old(args, *a, **kw)
    subprocess.Popen = popen

def remap_ports():
    import http.server, multiprocessing.connection as conn
    port_base = int(os.getenv('L2_PORT_BASE', '12600'))

    def address(a):
        if isinstance(a, tuple) and len(a) == 2 and isinstance(a[1], int) and (a[0] in ['127.0.0.1', 'localhost', '0.0.0.0']) and (a[1] % 100 in [12, 14, 16, 18]):
            return (a[0], port_base + a[1] % 100)
        return a
    old_server = http.server.HTTPServer

    class Server(old_server):

        def __init__(self, a, *args, **kw):
            super().__init__(address(a), *args, **kw)
            print('L2_SERVICE_BOUND', flush=True)
    http.server.HTTPServer = Server
    old_listener = conn.Listener
    old_client = conn.Client

    def listener(a, *args, **kw):
        server = old_listener(address(a), *args, **kw)
        print('L2_SERVICE_BOUND', flush=True)
        return server
    conn.Listener = listener
    conn.Client = lambda a, *args, **kw: old_client(address(a), *args, **kw)

def prepare():
    from safety_bridge import SafetyRegistry
    from prepare_fresh_repeat_tests import parse, section
    reg = SafetyRegistry()
    for kind, entry in list(base.S.items()):
        meta = reg.resolve(entry[3])
        fixtures = section(parse(meta.bddl_path.read_text()), ':fixtures')
        workspace = next((x for x in fixtures[1:] if x in ['main_table', 'kitchen_table', 'living_room_table', 'study_table', 'floor']))
        base.S[kind] = (*entry[:4], workspace, entry[5])
        expected = {'soda': 'soda', 'porcelain': 'porcelain', 'banana': 'banana', 'bowl_handover': 'bowl'}.get(kind)
        if expected:
            assert expected in meta.task_name, (kind, meta.task_name)
    base.prepare()
    for kind in base.S:
        _, _, out, *_ = paths(kind)
        p = out / 'manifest.json'
        m = json.loads(p.read_text())
        m['task_definition'] = 'complete official L2 BDDL and its own saved states; no L0 obstacle substitution'
        m['image_noise_only_addition'] = True
        if kind == 'cheese':
            m['official_scoring_note'] = 'Released L2 constraint list duplicates cream_cheese/bottle contact and omits soup/bottle contact; retained literally, native and contactfix-v2 reported separately.'
        save(p, m)

def load_adapter(kind):
    import test_affordance_frozen as common
    common.paths = paths
    common.status = status
    common.verify = verify
    _, code, out, gpu, vision, ports = paths(kind)
    os.environ['ASPIRE_HELDOUT_OUTPUT'] = str(out)
    mod = importlib.import_module(base.S[kind][5])
    mod.paths = paths
    mod.status = lambda *a, **kw: status(kind, *(a[1:] if a and isinstance(a[0], str) else a), **kw)
    mod.verify = lambda *a: verify(kind)
    if hasattr(mod, 'OUT'):
        mod.OUT = out
    if hasattr(mod, 'OUTPUT'):
        mod.OUTPUT = out
    if hasattr(mod, 'CODE'):
        mod.CODE = code
    if hasattr(mod, 'MANIFEST'):
        mod.MANIFEST = verify(kind)
    if kind in ['soda']:
        mod.SIM_GPU = gpu
        mod.PERCEPTION_GPU = vision
        mod.DINO_PORT = ports + 12
        mod.SAM_PORT = ports + 14
    if kind == 'human_cheese' and os.environ.get('L2_IN_WORKER') == '1':
        import host
        host.ew.glass_blur = OFFICIAL_GLASS
    if kind == 'book' and os.environ.get('L2_IN_WORKER') == '1':
        source = Path(mod.__file__).read_text()
        start = source.index("  if kind=='book':\n   # Preserve the frozen book host")
        end = source.index("  result.update(initialization='validated'", start)
        source = source[:start] + '  e,o,_,init=initialize(row,shim,created_environment=(e,o,{}))\n' + source[end:]
        import ast
        tree = ast.parse(source)
        node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'worker'))
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(mod.__file__) + ' [L2 initialization adapter]', 'exec'), mod.__dict__)
    if kind == 'porcelain' and os.environ.get('L2_IN_WORKER') == '1':
        import host
        bridge = {}
        original_make = host.make
        original_wrap = mod.wrap_native

        def make(*a, **kw):
            answer = original_make(*a, **kw)
            bridge['raw'] = answer[0]
            return answer

        def wrap(domain, control):
            e = original_wrap(domain, control)
            bridge['score'] = e
            bridge['raw'].step = e.step
            return e

        class Monitor:

            def __init__(self, domain):
                self.e = bridge['score']

            def begin(self):
                pass

            def sample(self, *a):
                pass

            @property
            def first(self):
                return self.e.first_violation

            def report(self, *a):
                e = self.e
                bad = any((any((s.get('native_cost') or {}).values()) for s in e.samples))
                return dict(native_goal=e.raw_goal_seen, native_violation=bad, native_safe_success=e.raw_goal_seen and (not bad), violation=e.violated, safe_success=e.check_success(), first=e.first_violation, scoring='actual official L2 predicates with contactfix-v2')
        host.make = make
        host.Monitor = Monitor
        mod.wrap_native = wrap
    old = mod.worker
    if kind in ['human_cheese', 'human_moka', 'human_microwave', 'frypan']:
        mod.worker = lambda k, i, folder: old(i, folder)
    elif kind in ['soda', 'bowl_handover', 'cheese']:
        mod.worker = lambda k, i, folder: old(i)
    return mod
base.load_adapter = load_adapter

def install_saved_state(kind, i):
    import numpy as np
    from safety_bridge import SafetyRegistry
    from libero.libero.envs.bddl_base_domain import BDDLBaseDomain
    reg = SafetyRegistry()
    meta = reg.resolve(base.S[kind][3])
    state = np.asarray(reg.get_init_states(meta)[i])
    assert hashlib.sha256(state.tobytes()).hexdigest() == verify(kind)['cases'][i]['initial_state_sha256']
    original = BDDLBaseDomain.reset

    def reset(domain, *a, **kw):
        original(domain, *a, **kw)
        domain.sim.set_state_from_flattened(state.copy())
        domain.sim.data.time = 0
        domain.sim.forward()
        domain._post_process()
        domain._update_observables(force=True)
        return domain._get_observations()
    BDDLBaseDomain.reset = reset
    from safety_bridge import LiberoAdapter
    old_reset = LiberoAdapter.reset

    def adapter_reset(self, ref, seed):
        original_registry = self.registry

        class Registry:

            def resolve(self, *a, **kw):
                return meta

            def get_init_states(self, *a):
                return reg.get_init_states(meta)

            def __getattr__(self, name):
                return getattr(original_registry, name)
        self.registry = Registry()
        return old_reset(self, meta.task_ref, seed)
    LiberoAdapter.reset = adapter_reset
    return (meta, state)

def install_initialization_compat():
    """Independent initialization only; source policy and scoring stay frozen."""
    global INITIALIZATION_SOURCE
    import handover_initialization as initialization
    source = Path(initialization.__file__).read_text()
    old = 'm.geom_size[table,2]))'
    assert source.count(old) == 1
    source = source.replace(old, 'np.abs(s.data.geom_xmat[table].reshape(3,3)[2])@m.geom_size[table]))')
    old = "  def table_region(support):return support.startswith(('main_table','kitchen_table','living_room_table','study_table','floor_'))"
    new = "  def table_region(support):\n   prefixes=('main_table','kitchen_table','living_room_table','study_table','floor_')\n   if support.startswith(prefixes):return True\n   regions=d.parsed_problem.get('regions',{})\n   matches=[v for key,v in regions.items() if key==support or key.endswith('_'+support)]\n   return any(v.get('target','').startswith(prefixes) for v in matches)\n".rstrip()
    assert source.count(old) == 1
    source = source.replace(old, '')
    anchor = "  rng=np.random.default_rng(np.random.SeedSequence([row['seed'],17329]))"
    repair = "  def restore_outside_table_xy(name,support,q):\n   half=np.abs(s.data.geom_xmat[table].reshape(3,3))@m.geom_size[table]\n   if int(m.geom_type[table])!=6 or not np.any(np.abs(q[:2]-s.data.geom_xpos[table,:2])>half[:2]-.005):return q\n   sites=[key for key in d.object_sites_dict if key==support or key.endswith('_'+support)]\n   if len(sites)!=1:raise ValueError('Cannot resolve original table region for '+name)\n   site=sites[0];center=s.data.get_site_xpos(site);size=np.asarray(d.object_sites_dict[site].size)\n   before=q.copy();q[:2]=np.clip(q[:2],center[:2]-.9*size[:2],center[:2]+.9*size[:2]);set_pose(name,q)\n   repairs.append(dict(object=name,reason='restore object outside tabletop to its original declared support region',support=support,before=before.tolist(),after=q.tolist()))\n   return q\n".rstrip()
    assert source.count(anchor) == 1
    source = source.replace(anchor, new + '\n' + repair + '\n' + anchor)
    old = 'q=before.copy();q[2]+=table_z-lowest(name)-.000005'
    assert source.count(old) == 1
    source = source.replace(old, 'q=restore_outside_table_xy(name,relation[2],before.copy());q[2]+=table_z-lowest(name)-.000005')
    source = source.replace("not relation[2].startswith(('main_table','kitchen_table','living_room_table','study_table','floor_'))", 'not table_region(relation[2])')
    source = source.replace("if support.startswith(('main_table','kitchen_table','living_room_table','study_table','floor_')):continue", 'if table_region(support):continue')
    source = source.replace("VERSION='independent-table-support-v8'", "VERSION='independent-L2-world-support-v9'")
    source = source.replace('  warmup=20\n', '  warmup=60\n')
    old = "  missing=missing_supports()\n  if missing:raise ValueError('Prescribed initial support missing: '+str([(n,sup) for n,sup,_ in missing]))"
    new = "  missing=missing_supports()\n  for name,support,allowed in missing:\n   # Preserve valid L2 rotations. Try nominal upright orientation only after\n   # the original pose and the original-orientation support repair both failed.\n   if table_region(support) or support not in d.object_sites_dict:continue\n   parent=d.object_sites_dict[support].parent_name\n   if parent in dynamic_names:continue\n   obj=d.get_object(name);joint=obj.joints[0];before=s.data.get_joint_qpos(joint).copy();q=initial[name].copy()\n   adr=m.get_joint_qpos_addr(joint);adr=adr[0] if isinstance(adr,tuple) else adr\n   w,x,y,z=q[3:7];yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z));a=np.cos(yaw/2);b=np.sin(yaw/2)\n   w,x,y,z=np.asarray(m.qpos0[adr+3:adr+7]);q[3:7]=[a*w-b*z,a*x-b*y,a*y+b*x,a*z+b*w]\n   q[:2]=s.data.body_xpos[d.obj_body_id[parent],:2];q[2]=s.data.get_site_xpos(support)[2]+.25\n   for _ in range(500):\n    set_pose(name,q)\n    if any(g in allowed for c,g in contacts(name)):break\n    q[2]-=.001\n   else:continue\n   q[2]+=.0002;set_pose(name,q)\n   for _ in range(40):o=e.step(neutral_action)[0]\n   warmup+=40\n   repairs.append(dict(object=name,reason='restore failed fixture support with nominal upright orientation after original-orientation stability failure',support=support,before=before.tolist(),after=s.data.get_joint_qpos(joint).copy().tolist()))\n  missing=missing_supports()\n  if missing:raise ValueError('Prescribed initial support missing: '+str([(n,sup) for n,sup,_ in missing]))\n".rstrip()
    assert source.count(old) == 1
    source = source.replace(old, new)
    old = "  if max_speed>.05:raise ValueError('Initial object still moving: '+str(max_speed))"
    new = "  while max_speed>.05 and warmup<200:\n   for _ in range(20):o=e.step(neutral_action)[0]\n   warmup+=20\n   max_speed=max(float(np.linalg.norm(s.data.get_joint_qvel(d.get_object(n).joints[0])[:3])) for n in d.objects_dict if n!='left_hand_1' and n not in dynamic_names and d.get_object(n).joints)\n  if max_speed>.05:raise ValueError('Initial object still moving: '+str(max_speed))\n  if missing_supports():raise ValueError('Initial prescribed support lost during additional settling')\n  if not np.isfinite(s.data.qpos).all() or any(c['violated'] for c in host.evaluate_all_constraints(d)) or e.native.check_success():raise ValueError('Invalid initial state after additional settling')\n".rstrip()
    assert source.count(old) == 1
    source = source.replace(old, new)
    INITIALIZATION_SOURCE = source
    namespace = {'__name__': 'l2_independent_initialization'}
    exec(compile(source, '<L2 independent world-coordinate support>', 'exec'), namespace)
    settled = namespace['initialize']

    def initialize(*a, **kw):
        e, o, fp, report = settled(*a, **kw)
        d = e.native.env
        report['l2_world_coordinate_support_height'] = True
        regions = d.parsed_problem.get('regions', {})
        report['initial_support_aliases'] = [dict(original=rel[2], resolved=key) for rel in d.parsed_problem['initial_state'] if len(rel) == 3 and rel[0].lower() == 'on' and (rel[2] not in d.object_sites_dict) and (rel[2] not in d.objects_dict) for key in regions if key.endswith('_' + rel[2])]
        report['initial_relation_predicates'] = [dict(relation=rel, value=bool(d._eval_predicate(rel))) for rel in d.parsed_problem['initial_state'] if len(rel) == 3 and rel[2] in d.object_sites_dict]
        report['validation_basis'] = 'physical prescribed support, finite state, unchanged safety/goal and speed gate; original On-site predicate values reported separately'
        return (e, o, fp, report)
    initialization.initialize = initialize

def worker(kind, i, folder):
    global OFFICIAL_GLASS
    os.environ['L2_IN_WORKER'] = '1'
    from libero.libero.envs import env_wrapper as ew
    OFFICIAL_GLASS = ew.glass_blur
    remap_processes()
    remap_ports()
    meta, state = install_saved_state(kind, i)
    install_initialization_compat()
    if kind != 'cheese':
        return base.worker(kind, i, folder)
    import numpy as np, safety_bridge
    from types import SimpleNamespace
    _, code, out, gpu, _, _ = paths(kind)
    m = verify(kind)
    row = m['cases'][i]
    original = safety_bridge.ScoredEnvironment

    class Saved(original):

        def __init__(self, **kw):
            kw.update(bddl_file_name=row['bddl'], render_gpu_device_id=gpu, horizon=1000)
            super().__init__(**kw)

        def reset(self):
            self.native.reset()
            return self.native.set_init_state(state.copy())
    safety_bridge.ScoredEnvironment = Saved
    sys.path.insert(0, str(code))
    os.chdir(folder)
    mod = load_adapter(kind)
    import initialization, protocol
    protocol.meta = meta

    def initialize(c):
        from handover_initialization import initialize as helper
        e, raw = protocol.make(c)
        e, raw, _, report = helper(row, SimpleNamespace(evaluate_all_constraints=safety_bridge.evaluate_all_constraints), created_environment=(e, raw, {}))
        report['valid'] = True
        return (e, raw, report)
    initialization.initialize = initialize

    def record(p, x):
        if Path(p).name == 'evaluation.json':
            x.update(level=2, official_task_ref=meta.task_ref, official_saved_state_id=i, init_mode='official_saved_state', initial_state_sha256=row['initial_state_sha256'], effective_layout_seed=None, noise=row['noise'], noise_seed=row['seed'], max_policy_steps=600, external_l2_harness_sha256=base.sha(SELF), official_scoring_note=m.get('official_scoring_note'))
            save(Path(folder) / 'result.json', x)
        else:
            save(p, x)
    mod.save = record
    mod.worker(kind, i, folder)

def service(kind, name, folder):
    remap_ports()
    mod = load_adapter(kind)
    _, _, _, _, _, ports = paths(kind)
    if kind == 'frypan':
        return mod.service('cu' if name == 'plan' else name, folder)
    if kind in ['moka', 'book']:
        return mod.service(kind, 'cu' if name == 'plan' else name, folder)
    if kind in ['human_cheese', 'human_moka']:
        return mod.service(name, folder)
    if kind == 'human_microwave':
        return mod.service(name)
    if kind == 'soda':
        if name == 'dino':
            return mod.dino_service()
        from cap_harness.providers.sam3.service import main
        sys.argv = ['sam3', '--port', str(ports + 14), '--checkpoint', str(B / 'models/sam3/sam3.pt')]
        return main()
    if kind in ['lemon', 'hammer', 'fork', 'porcelain', 'human_book', 'human_bowl']:
        return mod.service(kind, name)
    if kind == 'microwave':
        return mod.service(kind, name)
    if kind == 'banana':
        return mod.service(kind, name, folder)
    raise ValueError('Service is internal for ' + kind)

def launch(kind, case_ids=None):
    import fcntl
    _, _, out, gpu, vision, ports = paths(kind)
    verify(kind)
    lock = open(RT / f'heldout_gpu{gpu}.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    names = [] if kind in ['cheese', 'bowl_handover'] else ['dino', 'sam'] if kind in ['soda', 'human_microwave'] else ['dino', 'sam', 'plan']
    auth = kind in ['microwave', 'human_cheese', 'human_moka', 'frypan', 'moka', 'book']
    procs = []
    failure = None
    with tempfile.TemporaryDirectory(prefix='L2-' + kind + '-') as folder:
        key = os.urandom(32)
        (Path(folder) / '.key').write_bytes(key)
        (Path(folder) / 'key').write_bytes(key)
        try:
            status(kind, phase='loading_services')
            for name in names:
                py = '/data20t/embodied/share/inter-nav/envs/CapNav/bin/python' if name == 'dino' else str(B / 'ASPIRE/.venv-sam3/bin/python') if name == 'sam' else str(B / 'ASPIRE/.venv-curobo/bin/python')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(vision if name in ['dino', 'sam'] else gpu), HF_HUB_OFFLINE='1', PYTHONHASHSEED='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MAGICK_THREAD_LIMIT='1', PYTHONDONTWRITEBYTECODE='1', CAP_HARNESS_SAM3_CHECKPOINT=str(B / 'models/sam3/sam3.pt'), MICRO_KEY=key.hex(), L2_KIND=kind, DETECTOR='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb')
                if name == 'dino':
                    env['PYTHONPATH'] = ''
                log = open(Path(folder) / (name + '.log'), 'w')
                p = subprocess.Popen([py, '-u', str(SELF), '--kind', kind, '--service', name, '--folder', folder], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                procs.append((p, log, name))
            deadline = time.time() + 450
            while names:
                ready = []
                for p, log, name in procs:
                    if auth:
                        text = Path(log.name).read_text()
                        ready.append('L2_SERVICE_BOUND' in text or 'BOUND ' + name in text or 'ready ' + name in text or ('Uvicorn running' in text) or (kind == 'frypan' and 'ready ' + ('cu' if name == 'plan' else name) in text))
                    else:
                        with socket.socket() as sock:
                            ready.append(sock.connect_ex(('127.0.0.1', ports + {'dino': 12, 'sam': 14, 'plan': 18}[name])) == 0)
                if all(ready):
                    break
                if time.time() > deadline or any((p.poll() is not None for p, _, _ in procs)):
                    raise RuntimeError('Service startup ' + str({n: Path(log.name).read_text()[-1800:] for p, log, n in procs}))
                time.sleep(3)
            for i in range(10) if case_ids is None else case_ids:
                dest = out / f'state_{i}/evaluation.json'
                if dest.exists() and json.loads(dest.read_text())['status'] != 'invalid':
                    continue
                result = Path(folder) / 'result.json'
                if result.exists():
                    result.unlink()
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu), PYTHONHASHSEED='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MAGICK_THREAD_LIMIT='1', PYTHONDONTWRITEBYTECODE='1', MICRO_KEY=key.hex(), L2_KIND=kind)
                with tempfile.TemporaryFile() as log:
                    p = subprocess.run([str(B / 'envs/libero-safety/bin/python'), '-B', '-u', str(SELF), '--kind', kind, '--worker', str(i), '--folder', folder], cwd=folder, env=env, stdout=log, stderr=log)
                    if p.returncode:
                        log.seek(0)
                        raise RuntimeError(log.read().decode(errors='replace')[-2800:])
                    log.seek(0)
                    diagnostic = log.read().decode(errors='replace')[-2300:]
                r = json.loads(result.read_text())
                if r['status'] == 'invalid':
                    raise RuntimeError('Invalid case ' + str(i) + ': ' + r['reason'] + '; ' + diagnostic)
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
    while True:
        q = json.loads(PREREQUISITE.read_text())
        if q['status'] in ['completed', 'paused_technical']:
            break
        time.sleep(20)
    base.queue()
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=list(base.S))
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--queue', action='store_true')
    p.add_argument('--service')
    p.add_argument('--worker', type=int)
    p.add_argument('--folder')
    p.add_argument('--launch', action='store_true')
    p.add_argument('--policy-child')
    a = p.parse_args()
    if a.policy_child:
        remap_processes()
        sys.path.insert(0, str(Path(a.policy_child).parent))
        runpy.run_path(a.policy_child, run_name='__main__')
    elif a.prepare:
        prepare()
    elif a.queue:
        queue()
    elif a.service:
        service(a.kind, a.service, a.folder)
    elif a.worker is not None:
        worker(a.kind, a.worker, a.folder)
    elif a.launch:
        launch(a.kind)
