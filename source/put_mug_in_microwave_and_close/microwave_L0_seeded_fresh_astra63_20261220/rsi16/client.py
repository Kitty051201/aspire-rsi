from multiprocessing.connection import Client
from pathlib import Path
def call(port,*args):
 with Client(('127.0.0.1',port),authkey=Path('.key').read_bytes().strip()) as c:
  c.send(args);r=c.recv()
  if isinstance(r,str):raise RuntimeError(r)
  return r
if __name__=='__main__':
 import pickle
 a,q,*_=pickle.load(open('sample','rb'))
 print(call(12612,a[0][0]))
 for name in ['mug','microwave','soap bottle','white box']:
  print(name,[(round(s,3),list(map(round,b)),int(m.sum())) for s,b,m in call(12614,a[0][0],name)[:2]])
 d,p=call(12618,a,q)
 print([(v.shape,n,w) for v,n,w in d],p.shape,p.min(0),p.max(0))
 pickle.dump((d,p),open('map','wb'))
