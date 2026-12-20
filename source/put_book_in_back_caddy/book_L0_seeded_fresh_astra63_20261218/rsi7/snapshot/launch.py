import os,json,sys,time,hashlib,shutil,subprocess,fcntl
from pathlib import Path
from datetime import datetime,timezone
lock=open('.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
end=1797661789
n=int(sys.argv[1]);cases=[int(i) for i in sys.argv[2].split(',')];assert 0<=n<=20 and time.time()<end and all(0<=i<10 for i in cases) and (n or cases==[0])
v='rsi'+str(n) if n else 'baseline'
dir=Path(v);src=dir/'snapshot';dev=dir/'series'/('C1' if n else 'B0')/'development'
def write(path,s):
    tmp=path.with_suffix('.new');tmp.write_text(json.dumps(s,indent=2));tmp.replace(path)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
status=Path('status.json')
st=json.loads(status.read_text())
if not src.exists():
    assert n==(st['rsi_used']+1 if st['version']!='preflight' else 0)
    src.mkdir(parents=True)
    files='geometry.py config.py bootstrap.py host.py robot.py runner.py policy.py perceive.py rpc.py vision.py depth.py planner.py start.sh cu.sh vision.sh services.sh launch.py cases.json scoring.json reproduction.json'.split()
    for x in files:shutil.copy2(x,src/x)
    manifest=dict(files={x:sha(src/x) for x in files},environment=json.load(open('environment.json')),gpu_nondeterminism='fixed RNG and PYTHONHASHSEED; Warp, GPU reductions, physics and CUDA graph planning not bitwise guaranteed')
    write(src/'manifest.json',manifest)
    st.update(version=v,rsi_used=n,successful=[],failed=[],invalid=[],untested=list(range(10)),steps={},changes=sys.argv[3],stage='deployed',step=0)
    write(status,st)
assert st['version']==v
for x,h in json.load(open(src/'manifest.json'))['files'].items():assert sha(src/x)==h
assert sha('cases.json')==sha(src/'cases.json')
for i in cases:
    if time.time()>=end:break
    out=dev/f'state_{i}';out.mkdir(parents=True,exist_ok=True)
    if (out/'evaluation.json').exists():continue
    with open(out/'run.log','a') as f:
        p=subprocess.run(['timeout','-k','5',str(max(1,int(end-time.time()))),sys.executable,'-u',str(src/'runner.py'),str(i),str(out),*sys.argv[4:]],stdout=f,stderr=subprocess.STDOUT)
    st=json.loads(status.read_text())
    if i in st['untested']:st['untested'].remove(i)
    if i in st['invalid']:st['invalid'].remove(i)
    if p.returncode:
        st['invalid'].append(i);st['stage']='technical_or_initialization';write(status,st);break
    result=json.load(open(out/'evaluation.json'));st['steps'][str(i)]=result['steps']
    st['successful' if result['success'] else 'failed'].append(i)
    st.update(stage='completed',step=result['steps'],remaining_seconds=round(end-time.time()),elapsed_seconds=round(time.time()-end+54000))
    write(status,st)
    if len(st['successful'])==10 or (dir/'stop_after_case').exists():break
