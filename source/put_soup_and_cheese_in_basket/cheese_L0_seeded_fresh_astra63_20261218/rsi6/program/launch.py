import os,sys,subprocess as sp,json,time,shutil,hashlib,fcntl,signal
from pathlib import Path
from datetime import datetime
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
 tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def read(p):return json.loads(Path(p).read_text())
lock=open('task.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assignment=read('assignment.json')
deadline=datetime.fromisoformat('2026-12-19T02:17:08+00:00').timestamp()
start=deadline-54000
n=int(sys.argv[1]);indices=list(map(int,sys.argv[2].split(',')))
assert 0<=n<=20 and all(0<=i<10 for i in indices) and (n or indices==[0]) and time.time()<deadline
name='rsi'+str(n) if n else 'baseline'
base=Path(name);snap=base/'program'
dev=base/'series'/('C1' if n else 'B0')/'development'
sources='host.py refine.py recording.py scene.py protocol.py initialization.py camera.py run.py policy.py motion.py vision.py model.py perception_depth.py launch.py setup.sh envtest.sh'.split()
version=dict(round=n,source={p:H(p) for p in sources},mapping=H('multi4.json'),environment=H('environment.json'))
if not snap.exists():
 if n:assert (Path('baseline' if n==1 else 'rsi'+str(n-1))/'program'/'version.json').exists()
 snap.mkdir(parents=True)
 for p in sources:shutil.copy(p,snap)
 save(snap/'version.json',version)
 (base/'analysis.md').write_text(sys.argv[3]+'\n')
assert read(snap/'version.json')==version and all(H(snap/p)==version['source'][p] for p in sources)
def status():
 results={int(p.parent.name.split('_')[1]):read(p) for p in dev.glob('state_*/outcome.json')}
 s=dict(agent="cheese_seeded_astra63_fresh",version=name,environment='multi-v4',change=(base/'analysis.md').read_text(),current=None,current_step=0,phase='idle',elapsed_seconds=int(time.time()-start),remaining_seconds=int(deadline-time.time()),start=assignment['start_time_utc'],deadline=assignment['deadline_utc'],completed=0,success=[],failure=[],invalid=[],untested=sorted(set(range(10))-set(results)),steps={})
 for i,d in results.items():
  s['steps'][i]=d['steps']
  key='success' if d['success'] else 'invalid' if d['reason'] in ('invalid_initialization','technical','developer_stopped','time_limit') else 'failure'
  s[key].append(i)
 s['completed']=len(s['success'])+len(s['failure'])
 save('status.json',s);return s
for i in indices:
 if time.time()>=deadline-20 or Path('pause').exists():break
 s=status()
 out=dev/('state_'+str(i))
 if (out/'outcome.json').exists():
  if i not in s['invalid']:continue
  prior=read(out/'outcome.json')
  if prior['reason'] not in ('technical','invalid_initialization'):break
  archive=base/('technical_'+str(i)+'_'+str(int(time.time())))
  out.rename(archive)
 out.mkdir(parents=True)
 with (out/'run.log').open('w') as log:
  p=sp.Popen([sys.executable,'-u',str(snap/'run.py'),str(i),str(out)]+sys.argv[4:],stdout=log,stderr=sp.STDOUT)
  while p.poll() is None:
   if time.time()>=deadline-10 or Path('stop_case').exists():
    p.terminate()
    try:p.wait(8)
    except sp.TimeoutExpired:p.kill()
    break
   time.sleep(2)
 if not (out/'outcome.json').exists():
  save(out/'outcome.json',dict(steps=read('status.json')['current_step'],reason='technical',success=False))
 s=status()
 if i in s['invalid'] or len(s['success'])==10:break
