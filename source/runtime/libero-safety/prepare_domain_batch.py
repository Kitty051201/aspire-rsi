"""Configure and validate this distribution without starting policy trials."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from randomized_transfer_20261218_domain import CONFIG

base = Path('/data20t/embodied/why/aspire')
runtime = base / 'runtime/libero-safety'
prefix = 'randomized_transfer_20261218'
plan_path = runtime / (prefix + '_plan.json')
plan = json.loads(plan_path.read_text())
# Finish normal two-lane jobs before the larger frozen cheese verifier.
order = ['bowl', 'frypan', 'banana', 'cheese', 'bowl_handover', 'soda']
plan.sort(key=lambda m: order.index(m['kind']))
for m in plan:
    exp = base / m['task'] / 'seeded_L0_20261218'
    assert not list(exp.glob('seed_*')), 'old results still present'
    for name, h in m['program_sha256'].items():
        assert hashlib.sha256((exp / 'program' / name).read_bytes()).hexdigest() == h, (m['kind'], name)
    manifest = json.loads((exp / 'manifest.json').read_text())
    manifest.update(randomization_protocol=CONFIG['version'], randomization_configuration=CONFIG,
                    layout_distribution='expanded root workspace sampler ranges; conditional supports retained',
                    benchmark_protocol='custom robustness evaluation using unchanged official goal and safety predicates')
    (exp / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    m.update(randomization_protocol=CONFIG['version'], randomization_configuration=CONFIG)
plan_path.write_text(json.dumps(plan, indent=2))


def check(m):
    gpu = 2 if m['lane'] == 0 else 5
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu),
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    command = [sys.executable, str(runtime / (prefix + '_preflight.py')),
               '--task', m['task_ref'], '--seed', '2026121802']
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=300)
        records = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
        last = records[-1] if records else {}
        if result.returncode or last.get('status') != 'passed':
            return {'kind': m['kind'], 'status': 'technical_error',
                    'error': (result.stderr + result.stdout)[-2000:]}
        return {'kind': m['kind'], 'status': 'passed', 'task_ref': m['task_ref'],
                'seed': last['seed'], 'initial_goal': last['initial_goal'],
                'initial_violations': last['initial_violations'],
                'changed': last['changed'], 'layout_samplers': last['layout_samplers'],
                'camera_observations': last['camera_observations'], 'fingerprint': last['fingerprint']}
    except Exception as e:
        return {'kind': m['kind'], 'status': 'technical_error', 'error': repr(e)}


# Two independent initialization checks; no model services or robot actions.
# Keep same-lane items sequential so no more than two simulations coexist.
def lane_checks(lane):
    records = []
    for m in plan:
        if m['lane'] != lane:
            continue
        record = check(m)
        records.append(record)
        print(json.dumps({k: v for k, v in record.items() if k in
                          ['kind', 'status', 'initial_goal', 'initial_violations', 'error']}), flush=True)
    return records


with ThreadPoolExecutor(max_workers=2) as executor:
    futures = [executor.submit(lane_checks, lane) for lane in [0, 1]]
    records = [r for future in futures for r in future.result()]
passed = all(r['status'] == 'passed' for r in records)
report = {'status': 'passed' if passed else 'technical_error', 'configuration': CONFIG,
          'frozen_program_hashes_verified': True, 'checks': records}
(runtime / (prefix + '_preflight_report.json')).write_text(json.dumps(report, indent=2))
print(json.dumps({'all_interfaces_passed': passed, 'checked': len(records)}), flush=True)
sys.exit(0 if passed else 1)
