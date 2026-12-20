import numpy as np, io,base64,json,urllib.request
from PIL import Image
def call(port,path,data):
 req=urllib.request.Request(f'http://127.0.0.1:{port}/'+path,data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req,timeout=180))
def image(rgb):
 b=io.BytesIO();Image.fromarray(rgb).save(b,'PNG')
 return base64.b64encode(b.getvalue()).decode()
def sam(rgb,name):
 found=call(12614,'segment',dict(text_prompt=name,image_base64=image(rgb)))['results']
 return [(r['score'],np.frombuffer(base64.b64decode(r['mask_base64']),dtype=np.bool_).reshape(r['shape']),r['box']) for r in found[:5]]
if __name__=='__main__':
 for name in ['soda can','hand','tin can','palm']:
  print(name,[(round(s,3),m.sum(),np.round(b).tolist()) for s,m,b in sam(np.load('a.npz')['rgb'],name)])
import subprocess,os,sys
from pathlib import Path
class Engine:
 def __init__(self):
  repo=os.environ['ASPIRE_REPO']
  self.sub=subprocess.Popen([repo+'/.venv-curobo/bin/python','-u',str(Path(__file__).with_name('engine.py'))],env=dict(os.environ,PYTHONPATH=repo+'/src:'+repo+'/third_party/curobo'),stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 def ask(self,**data):
  b=io.BytesIO();np.savez(b,**data)
  self.sub.stdin.write(base64.b64encode(b.getvalue())+b'\n');self.sub.stdin.flush()
  for line in self.sub.stdout:
   if line.startswith(b'RESULT'):
    result=dict(np.load(io.BytesIO(base64.b64decode(line[6:]))))
    if 'error' in result:raise RuntimeError(str(result['error']))
    return result
  raise RuntimeError('engine offline')
 def close(self):
  self.sub.stdin.close()
  self.sub.wait(timeout=40)
