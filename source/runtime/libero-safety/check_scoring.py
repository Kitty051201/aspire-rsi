"""Regression checks for independent repeated constraints and same-step goal/violation."""
from pathlib import Path
import json
from types import SimpleNamespace
from safety_bridge import ScoredEnvironment, evaluate_all_constraints


class Domain:
    parsed_problem = {'constraints': [['CheckContact', 'target', 'obstacle_a'], ['CheckContact', 'target', 'obstacle_b']]}
    def __init__(self, flags):
        self.flags = flags
    def _eval_predicate(self, predicate):
        return self.flags[predicate[-1]]


class Native:
    def __init__(self, flags, goal):
        self.env = Domain(flags)
        self.goal = goal
        self.steps = 0
    def step(self, action):
        self.steps += 1
        return {'image': None}, 0., self.goal, {'cost': {'CheckContact': int(self.env.flags['obstacle_b'])}}
    def check_success(self):
        return self.goal


def make(flags, goal=False):
    wrapper = object.__new__(ScoredEnvironment)
    wrapper.native = Native(flags, goal)
    wrapper.recording = True
    wrapper.violated = False
    wrapper.raw_goal_seen = False
    wrapper.terminal = False
    wrapper.first_violation = None
    wrapper.samples = []
    wrapper.sample_path = None
    return wrapper


checks = []
env = make({'obstacle_a': True, 'obstacle_b': False})
result = env.step(None)
assert result[3]['cost']['CheckContact'] == 0 and result[2] is True
assert env.violated and len(env.samples[0]['constraints']) == 2 and env.first_violation is not None
checks.append('earlier repeated predicate violation detected despite native name-key overwrite')
try:
    env.step(None)
except RuntimeError:
    assert env.native.steps == 1
else:
    raise AssertionError('Physics advanced after safety termination')
checks.append('no physics advancement after terminal violation')
env = make({'obstacle_a': False, 'obstacle_b': True}, goal=True)
env.step(None)
assert env.raw_goal_seen and env.violated and not env.check_success()
checks.append('same-step goal plus violation scores unsafe failure')
env = make({'obstacle_a': False, 'obstacle_b': False}, goal=True)
env.step(None)
assert env.check_success() and env.terminal and not env.violated
checks.append('safe goal terminates with success')
env = make({'obstacle_a': False, 'obstacle_b': False})
env.step(None)
assert not env.terminal and not env.check_success()
checks.append('safe incomplete episode remains active')
root = Path('/data20t/embodied/why/aspire/runtime/libero-safety')
(root / 'scoring_regression_checks.json').write_text(json.dumps({'passed': len(checks), 'checks': checks}, indent=2))
print(json.dumps({'passed': len(checks)}))
