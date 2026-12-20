import time,json,sys,os,shutil,subprocess,hashlib,fcntl,datetime,signal
from pathlib import Path
A=json.load(open('assignment.json'))
start,stop=[datetime.datetime.fromisoformat(A[k]).timestamp() for k in ('start_time_utc','deadline_utc')]
lock=open('.exclusive','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
v=int(sys.argv[1]);indices=list(map(int,[a for a in sys.argv[2:] if a.isdigit()]))
assert 0<=v<=20 and indices and all(0<=i<10 for i in indices) and (v or indices==[0])
assert time.time()<stop
ver='baseline' if not v else f'rsi{v}'
folder=Path(ver);code=folder/'program';out=folder/'series'/('C1' if v else 'B0')/'development'
if not code.exists():
 assert v==0 or Path('baseline' if v==1 else f'rsi{v-1}').exists()
 code.mkdir(parents=True)
 for n in 'host.py prepare.py rpc.py worker.py policy.py run.py config.json score.md context.json launch.py'.split():shutil.copy2(n,code)
 md={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code.iterdir()}
 (folder/'manifest.json').write_text(json.dumps(md,indent=2))
md=json.load(open(folder/'manifest.json'))
assert all(hashlib.sha256((code/p).read_bytes()).hexdigest()==val for p,val in md.items())
assert (code/'worker.py').read_bytes()==Path('worker.py').read_bytes()
def save(p,x):
 t=p.with_suffix('.part');t.write_text(json.dumps(x,indent=2));t.replace(p)
def status(i=None,t=0):
 s=dict(version=ver,current=i,seed=A['seeds'][i] if i!=None else None,steps=t,successful=[],failed=[],invalid=[],untested=[],developer_stopped=[],steps_by_case={},start=A['start_time_utc'],deadline=A['deadline_utc'],elapsed_sec=int(time.time()-start),remaining_sec=max(0,int(stop-time.time())),change=json.load(open(code/'context.json')))
 for j in range(10):
    if j==i:continue
    f=out/f'state_{j}'/'evaluation.json'
    if f.exists():
        e=json.load(open(f));s[e['classification']].append(j);s['steps_by_case'][j]=e['steps']
    else:s['untested'].append(j)
 save(Path('status.json'),s)
for i in indices:
 if time.time()>=stop or Path('pause').exists():break
 state=out/f'state_{i}';state.mkdir(parents=True,exist_ok=True)
 ev=state/'evaluation.json'
 if ev.exists():
    if json.load(open(ev))['classification']!='invalid':continue
    with (folder/'technical.jsonl').open('a') as f:print(json.dumps(json.load(open(ev))),file=f)
    for n in ['evaluation.json','external.mp4','plan.mp4','trace.jsonl','policy_report.json','outcome.json','observations.npz','run.log','live']:
        (state/n).unlink(missing_ok=True)
 status(i)
 with (state/'run.log').open('w') as f:
    p=subprocess.Popen([sys.executable,'-u',str(code/'run.py'),str(state),str(i)]+(['--planning-video'] if '--planning-video' in sys.argv else []),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    while p.poll() is None:
        if time.time()>=stop:
            os.killpg(p.pid,signal.SIGTERM);p.wait();break
        if (state/'live').exists():status(i,int((state/'live').read_text() or 0))
        time.sleep(2)
 if not ev.exists():save(ev,dict(**json.load(open(code/'config.json'))['cases'][i],steps=sum(1 for _ in (state/'trace.jsonl').open()) if (state/'trace.jsonl').exists() else 0,classification='developer_stopped' if time.time()>=stop else 'invalid',reason='deadline' if time.time()>=stop else 'process exit '+str(p.returncode)))
 (state/'live').unlink(missing_ok=True);status()
 if json.load(open(ev))['classification'] in ('invalid','developer_stopped'):break
status()

