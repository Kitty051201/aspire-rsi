from pathlib import Path
import os,time,json,sys,subprocess,shutil,hashlib,fcntl,datetime
lock=open('simulation.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
a=json.load(open('assignment.json'));deadline=datetime.datetime.fromisoformat(a['deadline_utc']).timestamp()
n=int(sys.argv[1]);ids=[int(j) for j in sys.argv[2:] if not j.startswith('--')]
assert 0<=n<=20 and (n or ids==[0]) and all(0<=j<=9 for j in ids) and time.time()<deadline-30
version='rsi'+str(n) if n else 'baseline'
base=Path(version);snap=base/'program';dev=base/'series'/('C1' if n else 'B0')/'development'
if not snap.exists():
 assert not n or Path('rsi'+str(n-1) if n>1 else 'baseline').is_dir()
 snap.mkdir(parents=True);dev.mkdir(parents=True)
 for name in 'host.py policy.py engine.py depth.py vision.py dino.py run.py render.py sam.sh dino.sh setup.sh analysis.md'.split():shutil.copy2(Path('draft')/name,snap/name)
 for name in ['cases.json','preflight.md','launch.py']:shutil.copy2(name,snap/name)
 for f in snap.iterdir():f.chmod(0o444)
digest=hashlib.sha256(b''.join(f.read_bytes() for f in sorted(snap.iterdir()) if f.is_file())).hexdigest()
for name in ['cases.json','preflight.md']:assert Path(name).read_bytes()==(snap/name).read_bytes()
def update(current=None):
 results={int(f.parent.name.split('_')[-1]):json.loads(f.read_text()) for f in dev.glob('state_*/evaluation.json')}
 s=dict(a,version=version,current=current,seed=None if current is None else a['seeds'][current],completed=len(results),steps={k:v.get('steps',0) for k,v in results.items()},untested=sorted(set(range(10))-results.keys()-{current}),summary=(snap/'analysis.md').read_text(),elapsed_s=int(time.time()-deadline+54000),remaining_s=max(0,int(deadline-time.time())),code=digest)
 for key in ['success','failed','invalid','developer_stopped']:s[key]=sorted(k for k,v in results.items() if v['status']==key)
 if current is not None:
  trace=dev/f'state_{current}'/'execution_trace.jsonl'
  s['current_steps']=len(trace.read_text().splitlines()) if trace.exists() else 0
 Path('status.tmp').write_text(json.dumps(s,indent=2));os.replace('status.tmp','status.json')
 return s
for i in ids:
 if time.time()>=deadline-30:break
 out=dev/f'state_{i}'
 if out.exists():
  old=json.load(open(out/'evaluation.json'))
  if old['status']!='invalid':continue
  with open(base/'technical.jsonl','a') as f:f.write(json.dumps([i,digest,old['termination'],old.get('steps')])+'\n')
  assert out.resolve().parent==dev.resolve() and not out.is_symlink()
  shutil.rmtree(out)
 free=int(subprocess.check_output(['nvidia-smi','-i','6','--query-gpu=memory.free','--format=csv,noheader,nounits']))
 if free<8500:break
 out.mkdir();update(i)
 with open(out/'run.log','w') as f:
  cmd=['timeout','-k','12',str(int(deadline-time.time()-15)),sys.executable,'-Bu',str(snap/'run.py'),str(i),version,digest]+(['--planning-video'] if '--planning-video' in sys.argv else [])
  p=subprocess.Popen(cmd,stdout=f,stderr=f)
  while p.poll() is None:
   try:p.wait(20)
   except subprocess.TimeoutExpired:update(i)
 if not (out/'evaluation.json').exists():
  data=json.load(open('cases.json'))[i]
  data.update(status='invalid',termination='process exited '+str(p.returncode),steps=update(i)['current_steps'])
  (out/'evaluation.json').write_text(json.dumps(data))
 s=update()
 if s['invalid'] or len(s['success'])==10 or ('--stop' in sys.argv and i in s['failed']):break
