import pathlib,hashlib,json,sys,subprocess,imageio_ffmpeg
from pathlib import Path
root=Path.cwd()
r=Path(sys.argv[1])
snapshot=r/'snapshot'
def read(p):return json.loads(p.read_text())
code=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(snapshot.glob('*.py')))).hexdigest()
conf=read(snapshot/'config.json')
mapping=read(snapshot/'mapping.json')
for p,digest in conf['hashes'].items():
 with open(p,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,p
rows=[]
for i,m in enumerate(mapping):
 p=r/'series/C1/development'/f'state_{i}'
 e=read(p/'evaluation.json')
 assert all(e[k]==v for k,v in m.items()) and e['config']==conf and e['code_sha256']==code
 assert e['seed']==2026121801+i and e['official_saved_state_id']==None and e['development_case_index']==i
 assert e['initialization']['physical_initial_supports_validated']
 steps=e['steps']
 assert 0<=steps<=600 and [json.loads(x)[0] for x in (p/'trace.jsonl').read_text().splitlines()]==list(range(1,steps+1))
 for key,v in read(p/'outcome.json').items():assert e[key]==v
 if e['safe_success']:assert e['raw_goal'] and not e['violation'] and e['first_violation']==None
 assert read(p/'policy_report.json') and read(p/'observations.json') and (p/'run.log').stat().st_size
 assert len(list(p.glob('*.mp4')))==1
 fn=p/'external.mp4'
 movie=fn.read_bytes()
 assert 0<movie.index(b'moov')<movie.index(b'mdat')
 probe=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','info','-xerror','-i',str(fn),'-f','null','-'],capture_output=True,check=True).stderr.decode()
 assert 'Video: h264' in probe and 'yuv420p' in probe
 import re
 frames=int(re.findall(r'frame=\s*(\d+)',probe)[-1])
 assert frames==steps+1
 rows.append(dict(index=i,seed=m['seed'],noise=m['noise']['official_type'],severity=m['noise']['severity'],status=e['status'],steps=steps,frames=frames,warmup=e['initialization']['steps'],repairs=len(e['initialization']['repairs']),raw_goal=e['raw_goal'],native_event_steps=e['native_predicate_steps'],corrected_violation=e['violation']))
print(r,code,json.dumps(rows),flush=True)
json.dump(dict(snapshot=str(snapshot),code_sha256=code,checks='mapping, configuration, shared versions, initialization, all actions, independent outcomes, H264/yuv420p/faststart and full decode counts',cases=rows),open(r/'verification.json','w'),indent=2)


