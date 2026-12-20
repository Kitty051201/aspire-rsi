import json,hashlib,subprocess,os
from pathlib import Path
import imageio_ffmpeg as ff
folder=Path('rsi7')
cfg=json.load(open(folder/'config.json'))
for k,h in cfg['code'].items():assert hashlib.sha256((folder/k).read_bytes()).hexdigest()==h,k
cases=json.load(open(folder/'cases.json'))
for k in range(10):
 s=folder/'series'/'C1'/'development'/('state_'+str(k))
 if not (s/'outcome.json').exists():print(k,'pending');continue
 a=json.load(open(s/'evaluation.json'))
 assert a['config']==cfg
 assert all(a[key]==value for key,value in cases[k].items())
 assert a['official_saved_state_id']==None and a['seed']==2026121801+k
 assert all(a['initialization']['fixture_On'].values())
 steps=a['steps']
 assert steps==len(a['native_costs'])==len((s/'trace.jsonl').read_text().splitlines())<=600
 assert (s/'observations.npz').is_file() and (s/'policy_report.json').is_file()
 v=s/'external.mp4';data=v.read_bytes()
 assert data.index(b'moov')<data.index(b'mdat')
 meta,n=ff.count_frames_and_secs(str(v))
 assert meta==steps+1
 info=ff.read_frames(str(v));h=next(info);info.close()
 assert h['codec']=='h264' and 'yuv420p' in h['pix_fmt']
 print(k,steps,a['success'],a['violation'],a['raw_goal'],a['termination'],meta,any(any(j.values()) for j in a['native_costs'] if j is not None))

