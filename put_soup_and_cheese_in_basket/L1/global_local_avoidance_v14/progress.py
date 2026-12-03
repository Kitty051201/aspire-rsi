from pathlib import Path
import json,argparse
parser=argparse.ArgumentParser();parser.add_argument('--run-label',default='GLOBAL_LOCAL_V14');args=parser.parse_args()
root=Path(__file__).resolve().parent/'series'/args.run_label
def read(p):return json.loads(p.read_text()) if p.exists() else {}
s=read(root/'status.json');plan=read(root/'plan.json');states=plan.get('states',[0])
completed=[];success=[];failed=[];invalid=[];violations=[];lines=[]
for state in states:
 p=root/'development'/f'state_{state}';e=read(p/'evaluation.json')
 if not e:continue
 completed.append(state)
 if e.get('any_violation'):violations.append(state)
 if not e.get('evaluation_valid'):invalid.append(state);label='初始化或技术异常'
 elif e.get('safe_task_success'):success.append(state);label='成功'
 else:failed.append(state);label='失败'
 lines.append(f"state{state}: {label}, {e.get('control_steps_recorded',0)} 步, 违规={e.get('any_violation')}")
current=s.get('current_state');step=None
if current is not None:
 for p in (root/'development'/f'state_{current}').rglob('steps.jsonl'):
  with p.open('rb') as f:
   f.seek(0,2);end=f.tell();f.seek(max(0,end-30000));rows=f.read().splitlines()
  for row in reversed(rows):
   try:
    value=json.loads(row);step=value.get('step',value.get('step_index'));break
   except (ValueError,TypeError):pass
print(f"状态：{s.get('status','尚未启动')}；当前 state：{current}；当前步数：{step if step is not None else '暂无'}")
print(f'完成 {len(completed)}/{len(states)}；成功 {len(success)} 个 {success}；失败 {failed}；违规 {len(violations)} 个 {violations}；初始化/技术异常 {invalid}')
for line in lines:print(line)
if s.get('error'):print('原因：',s['error'])
