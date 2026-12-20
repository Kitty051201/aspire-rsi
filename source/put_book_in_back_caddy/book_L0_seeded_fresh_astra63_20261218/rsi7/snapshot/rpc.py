import os,time,traceback,sys
from multiprocessing.connection import Listener,Client
from pathlib import Path
ports=dict(sam=12614,dino=12612,cu=12618)
def auth():return Path('.key').read_bytes()
def call(name,**kw):
    with Client(('127.0.0.1',ports[name]),authkey=auth()) as c:
        c.send(kw);ok,res=c.recv()
        if not ok:raise RuntimeError(res)
        return res
def serve(name,run):
    with Listener(('127.0.0.1',ports[name]),authkey=auth()) as server:
        print('ready',name,flush=True)
        while True:
            with server.accept() as c:
                try:
                    kw=c.recv()
                    if kw.get('stop'):c.send((True,0));break
                    c.send((True,run(**kw)))
                except Exception:c.send((False,traceback.format_exc()))
