import sys,os,traceback,random,numpy as np
from multiprocessing.connection import Connection
name=sys.argv[1];conn=Connection(int(sys.argv[2]))
lib=__import__(name)
while True:
 try:fn,args=conn.recv()
 except EOFError:break
 try:conn.send((True,getattr(lib,fn)(*args)))
 except Exception as ex:
  traceback.print_exc()
  conn.send((False,str(ex)))
