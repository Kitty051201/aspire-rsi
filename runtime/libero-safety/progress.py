"""Read-only experiment progress, separate from frozen policy/runtime files."""
import argparse
import json
from pathlib import Path


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def last_step(state):
    files = [state/'observations/steps.jsonl']
    if not files[0].exists():
        files = list((state/'_episode').rglob('steps.jsonl'))
    for path in files:
        try:
            with path.open('rb') as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell()-16384))
                lines = stream.read().splitlines()
            for line in reversed(lines):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                for key in ('step_index', 'control_steps', 'control_step', 'step'):
                    if key in row:
                        return row[key]
        except OSError:
            pass
    return None


def report(round_path):
    status = read_json(round_path/'status.json')
    selected = status.get('selected_states', [])
    state_root = round_path/'development'
    if not state_root.exists() and any(round_path.glob('state_*')):
        state_root = round_path
    success, failed, invalid, rows = [], [], [], []
    for index in selected:
        state = state_root/f'state_{index}'
        evaluation = read_json(state/'evaluation.json')
        if not evaluation:
            continue
        steps = evaluation.get('control_steps_recorded')
        if steps is None:
            steps = evaluation.get('execution', {}).get('steps_executed')
        if steps is None:
            steps = evaluation.get('steps')
        valid = evaluation.get('evaluation_valid')
        if valid is None:
            valid = (evaluation.get('valid_episode') is True
                     and evaluation.get('program_ok', evaluation.get('execution',{}).get('program_ok',True)) is not False
                     and not evaluation.get('technical_error',False))
        successful = evaluation.get('full_task_success',evaluation.get('safe_task_success',evaluation.get('success',False)))
        if valid is not True:
            result = '无效（初始化或程序/服务异常）'
            invalid.append(index)
        elif successful:
            result = '成功'
            success.append(index)
        else:
            result = '失败'
            failed.append(index)
        rows.append((index, result, steps))
    labels = {'evaluating': '测试中', 'loading_providers': '加载服务中',
              'completed': '本批已结束', 'failed': '异常停止',
              'stopped_after_policy_failure': '因任务失败停止', 'not_started': '尚未启动'}
    stage = status.get('status', 'not_started')
    print(str(round_path))
    print('状态：'+labels.get(stage, stage))
    print('本批布局：'+(', '.join(map(str, selected)) or '未安排'))
    current = status.get('current_state')
    if current is not None:
        step = last_step(state_root/f'state_{current}')
        print(f'当前：state{current}，'+(f'已执行{step}步' if step is not None else '正在初始化'))
    elif stage not in ('completed', 'failed', 'stopped_after_policy_failure'):
        print('当前：尚未开始执行动作')
    print(f'本批完成：{len(rows)}/{len(selected)}；成功{len(success)}；失败{len(failed)}；无效{len(invalid)}')
    print('成功布局：'+(', '.join(map(str, success)) or '无'))
    if failed:
        print('失败布局：'+', '.join(map(str, failed)))
    if invalid:
        print('无效布局：'+', '.join(map(str, invalid)))
    for index, result, steps in rows:
        print(f'  state{index}：{result}，'+(f'{steps}步' if steps is not None else '步数未记录'))
    if rows:
        print(f'已完成布局合计：{sum(n for _,_,n in rows if isinstance(n,(int,float)))}步')
    if status.get('error'):
        print('异常：'+str(status['error']))
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rounds', nargs='*', type=Path)
    parser.add_argument('--l1', action='store_true', help='Show all prepared L1 baselines')
    parser.add_argument('--level', type=int, choices=[1,2], help='Show prepared baselines at this level')
    args = parser.parse_args()
    paths = args.rounds
    if args.l1 or args.level is not None:
        if args.l1 and args.level not in (None,1):
            parser.error('--l1 cannot be combined with another level')
        root = Path(__file__).resolve().parents[2]
        level = args.level if args.level is not None else 1
        paths += [p/'series/B0' for p in sorted(root.glob(f'*/L{level}/baseline'))]
    if not paths:
        parser.error('Provide an experiment round path, --level, or --l1')
    for path in paths:
        report(path)


if __name__ == '__main__':
    main()
