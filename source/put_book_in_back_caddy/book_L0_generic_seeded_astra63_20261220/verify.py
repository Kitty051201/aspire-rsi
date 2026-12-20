import json,subprocess,hashlib,imageio_ffmpeg,statistics
from pathlib import Path
from datetime import datetime
paths=['baseline','rsi1','rsi2','rsi3','rsi4']
subprocess.run(['python','summarize.py']+paths,check=True)
for v in paths:
 p=Path(v)
 subprocess.run(['sha256sum','-c','manifest'],cwd=p/'program',stdout=subprocess.DEVNULL,check=True)
 for efile in p.glob('series/*/development/state_*/evaluation.json'):
  d=efile.parent;e=json.loads(efile.read_text())
  assert sorted(f.name for f in d.iterdir())==['evaluation.json','external.mp4','observations','outcome.json','policy_report.json','run.log','trace.jsonl']
  assert [json.loads(line)['t'] for line in (d/'trace.jsonl').read_text().splitlines()]==list(range(1,e['policy_steps']+1))
  assert e['initialization']['physical_initial_supports_validated']
  n,_=imageio_ffmpeg.count_frames_and_secs(str(d/'external.mp4'));assert n==e['policy_steps']+1
  assert not e['native_violation'] and not e['violation']
  if v=='rsi4':
   assert e['status']=='success' and e['native_goal'] and e['safe_success']
   assert any(r['stage']=='held RGB-D' for r in json.loads((d/'policy_report.json').read_text()))
r=json.loads(Path('rsi4/results.json').read_text())
assert len(r)==10 and all(i['status']=='success' for i in r)
s=[i['steps'] for i in r]
rec=dict(version='rsi4',time=datetime.now().astimezone().isoformat(),protocol=json.loads(Path('rsi4/program/protocol.json').read_text()),hash=hashlib.sha256(Path('rsi4/program/manifest').read_bytes()).hexdigest(),mean=statistics.mean(s),median=statistics.median(s),steps=s,rounds={v:json.loads((Path(v)/'results.json').read_text()) for v in paths})
Path('frozen.json').write_text(json.dumps(rec,indent=2))
print(rec['time'],rec['mean'],rec['median'],s)
