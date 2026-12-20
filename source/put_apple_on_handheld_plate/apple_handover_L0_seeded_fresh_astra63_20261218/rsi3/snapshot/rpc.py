import os,traceback
from multiprocessing.connection import Listener,Client
from pathlib import Path
def api(port,fn=None,*args):
 cfg=dict(address=('127.0.0.1',port),authkey=Path(os.environ['TASK_KEY']).read_bytes())
 if callable(fn):
  with Listener(**cfg) as listener:
   while True:
    with listener.accept() as c:
     params=c.recv()
     if isinstance(params[0],str) and params[0]=='stop':c.send((True,None));return
     try:c.send((True,fn(*params)))
     except Exception:c.send((False,traceback.format_exc()))
 else:
  with Client(**cfg) as c:
   c.send((fn,*args));ok,x=c.recv()
   if not ok:raise RuntimeError(x)
   return x
