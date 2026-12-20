from pathlib import Path
import time,numpy as np,os
def call(k,**kw):
 b=Path(os.environ['BUS'])
 with open(b/(k+'.send'),'wb') as f:np.savez(f,**kw)
 os.replace(b/(k+'.send'),b/(k+'.in'))
 out=b/(k+'.out')
 for _ in range(4800):
  if out.exists():break
  time.sleep(.05)
 with np.load(out) as f:r=dict(f)
 out.unlink()
 if 'error' in r:raise RuntimeError(str(r['error']))
 return r
