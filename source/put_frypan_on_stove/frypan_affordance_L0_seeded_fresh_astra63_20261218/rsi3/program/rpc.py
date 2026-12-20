from multiprocessing.connection import Client
from pathlib import Path
import numpy as np,io
def call(name,**kw):
 with Client(('127.0.0.1',dict(sam=12614,dino=12612,cu=12618)[name]),authkey=Path('key').read_bytes()) as c:
    buf=io.BytesIO();np.savez(buf,**kw);c.send_bytes(buf.getvalue())
    r=dict(np.load(io.BytesIO(c.recv_bytes()),allow_pickle=False))
    if 'error' in r:raise RuntimeError(str(r['error']))
    return r
if __name__=='__main__':
 a=dict(np.load('sample.npz'))
 for n in ['cu','sam','dino']:
    try:
        r=call(n,prompt='frying pan',**a)
        np.savez(n+'.npz',**r)
        print(n,{k:v if v.size<50 else v.shape for k,v in r.items()})
        if n=='cu':
            p=r['xyz'];print(np.nanpercentile(p,[10,50,90],axis=(0,1)),a['tcp'],a['rot'])
    except Exception as e:print(str(e))

