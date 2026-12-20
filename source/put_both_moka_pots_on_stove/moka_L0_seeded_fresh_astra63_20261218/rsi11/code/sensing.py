import numpy as np
from multiprocessing.connection import Client
from pathlib import Path
def call(port,*args):
 with Client(('127.0.0.1',port),authkey=Path('.key').read_bytes()) as c:
  c.send(args)
  ok,r=c.recv()
  if not ok:raise RuntimeError(r)
  return r
def scan(obs):
 rgb,d,k,x,q=obs
 dep,pts,cnt=call(12618,'scan',d,k,x,q)
 y,u=np.indices(dep.shape)
 xyz=((np.stack((u,y,np.ones_like(y)),axis=-1)@np.linalg.inv(k).T)*dep[...,None])@x[:3,:3].T+x[:3,3]
 xyz[dep==0]=np.nan
 return xyz,pts,cnt
