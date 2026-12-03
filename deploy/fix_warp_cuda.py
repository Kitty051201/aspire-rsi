import pathlib,subprocess,hashlib,json,os
r=pathlib.Path('/data20t/embodied/why/aspire');state=r/'deploy/warp_cuda_fix.json'
report={'status':'downloading','version':'1.19.0+cu12','reason':'Warp default wheel CUDA 13.4 is incompatible with driver 550; use official same-version CUDA 12 build'}
def save():state.write_text(json.dumps(report,indent=2))
save()
name='warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl';wheel=r/'cache/wheels'/name
url='https://github.com/NVIDIA/warp/releases/download/v1.19.0/'+name.replace('+','%2B')
env=os.environ.copy();env['LD_LIBRARY_PATH']=str(r/'tools/aria2/usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
try:
 subprocess.run([str(r/'tools/aria2/usr/bin/aria2c'),'-c','-x','16','-s','16','--min-split-size=4M','--file-allocation=none','--summary-interval=15','--console-log-level=warn','--dir='+str(wheel.parent),'--out='+name,url],env=env,check=True)
 actual=hashlib.file_digest(wheel.open('rb'),'sha256').hexdigest()
 assert wheel.stat().st_size>10000000
 report.update(status='installing',sha256=actual,url=url);save()
 subprocess.run([str(r/'tools/uv/uv'),'pip','install','--python',str(r/'ASPIRE/.venv-curobo/bin/python'),'--no-deps',str(wheel)],check=True)
 report['status']='installed';save()
except Exception as e:report.update(status='failed',error=repr(e));save();raise
