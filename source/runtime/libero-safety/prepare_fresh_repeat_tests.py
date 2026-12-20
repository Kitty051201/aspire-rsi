"""Create new test recipes, preserving earlier experiments and frozen sources."""
import copy, hashlib, json, re, shutil
from pathlib import Path
B = Path('/data20t/embodied/why/aspire')
RT = B / 'runtime/libero-safety'
TASKS = {'blue_mug': ('pour_blue_mug_into_bowl', 'blue_mug_affordance_L0_seeded_fresh_astra63_20261220', 'rsi1')}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def parse(text):
    tokens = re.findall('\\(|\\)|[^\\s()]+', re.sub(';[^\\n]*', '', text))
    stack = []
    out = []
    for tok in tokens:
        if tok == '(':
            x = []
            (stack[-1] if stack else out).append(x)
            stack.append(x)
        elif tok == ')':
            stack.pop()
        else:
            stack[-1].append(tok)
    assert len(out) == 1 and (not stack)
    return out[0]

def section(t, n):
    return next((x for x in t if isinstance(x, list) and x and (x[0] == n)), None)

def emit(t, level=0):
    if not isinstance(t, list):
        return str(t)
    if not any((isinstance(x, list) for x in t)):
        return '(' + ' '.join(map(str, t)) + ')'
    return '(' + emit(t[0], level + 1) + ''.join(('\n' + '  ' * (level + 1) + emit(x, level + 1) for x in t[1:])) + ')'

def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2) + '\n')

def main():
    from libero.libero.envs import bddl_utils
    mp = RT / 'task_directory_map.json'
    mapping = json.loads(mp.read_text())
    report = []
    for kind, (parent, task, version) in TASKS.items():
        root = B / parent / task
        code = root / version
        out = code / '测试'
        target = B / parent / 'test_layouts' / task
        assert not list(out.glob('state_*/evaluation.json')), 'Test already started'
        old = B / parent / 'test_layouts' / task.replace('20261220', '20261218')
        m = copy.deepcopy(json.loads((old / 'manifest.json').read_text()))
        for row in m['cases']:
            assert 10 <= row['test_case_id'] < 20 and row['seed'] == 2026121801 + row['test_case_id']
            src = Path(row['bddl'])
            tree = parse(src.read_text())
            original = copy.deepcopy(tree)
            names = {x['name'] for x in row.get('extra_objects', [])}
            if names:
                objects = section(tree, ':objects')
                pending = []
                groups = []
                for token in objects[1:]:
                    if pending and pending[-1] == '-':
                        kept = [x for x in pending[:-1] if x not in names]
                        if kept:
                            groups.extend([*kept, '-', token])
                        pending = []
                    else:
                        pending.append(token)
                assert not pending
                objects[:] = [':objects', *groups]
                regions = section(tree, ':regions')
                regions[:] = [regions[0]] + [x for x in regions[1:] if not x[0].startswith('unseen_region_')]
                init = section(tree, ':init')
                init[:] = [init[0]] + [x for x in init[1:] if not (isinstance(x, list) and len(x) > 1 and (x[1] in names))]
            assert section(tree, ':goal') == section(original, ':goal') and section(tree, ':constraints') == section(original, ':constraints')
            dst = target / 'layouts' / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(emit(tree) + '\n')
            bddl_utils.robosuite_parse_problem(str(dst))
            scene = target / 'scenes' / Path(row['scene_xml']).name
            scene.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(row['scene_xml'], scene)
            assert sha(scene) == row['scene_sha256']
            row.update(bddl=str(dst), bddl_sha256=sha(dst), scene_xml=str(scene), extra_objects=[], extra_random_obstacles_enabled=False, physics_initialization_validated=False)
        files = {str(p): sha(p) for p in code.iterdir() if p.is_file() and p.suffix in ('.py', '.json')}
        m.update(task=task, frozen_version=version, policy_binding_pending=False, frozen_code_directory=str(code), frozen_file_sha256=files, parent_recipe=str(old / 'manifest.json'), development_added_obstacles=False, pending_extra_obstacles_enabled=False, evaluation_excluded_by_user=False, launch_authorized_after_task_development=True, configuration_revision='fresh-repeat-no-extra-noisy-heldout-20261220', step_limit=600, output_mode='compact_evaluation_only', independent_initialization_truth_allowed=True, policy_truth_allowed=False)
        save(target / 'manifest.json', m)
        save(out / 'manifest.json', m)
        mapping['tasks'][task] = str(root)
        mapping.setdefault('heldout_directories', {})[task] = str(target)
        group = mapping.setdefault('groups', {}).setdefault(parent, [])
        if task not in group:
            group.append(task)
        report.append(dict(kind=kind, source=str(code), test=str(out), seeds=[c['seed'] for c in m['cases']], added_obstacles=False))
    save(mp, mapping)
    print(json.dumps(report))
if __name__ == '__main__':
    main()
