from multiprocessing.connection import Client
import numpy as np
def call(port,*args):
 with Client(('127.0.0.1',port),authkey=open('.key','rb').read()) as conn:
  conn.send(args)
  x=conn.recv()
  if isinstance(x,str) and x.startswith('Traceback'):raise RuntimeError(x)
  return x
def cu(*args):return call(12812,*args)
def detect(rgb):
 return call(12818,rgb,'soup can. cream cheese box. basket. hand. bottle.'),call(12814,rgb,['soup can','cream cheese box','basket','hand','can','box'])
if __name__=='__main__':
 import sys
 o=dict(np.load('obs.npz'))
 if 'cu' in sys.argv:
  d,v,m,hand=cu('map',o)
  print(d.shape,v.shape,m,hand,np.percentile(v,[1,50,99],axis=0))
  np.savez('map.npz',d=d,v=v,hand=hand)
 if 'det' in sys.argv:
  a,b=detect(o['rgb'])
  print(a)
  for k,g in b.items(): print(k,[(round(s,2),m.sum()) for s,m in g])
  np.save('sem.npy',b)
