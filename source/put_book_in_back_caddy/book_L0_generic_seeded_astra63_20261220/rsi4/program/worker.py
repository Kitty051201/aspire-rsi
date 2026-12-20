import sys,traceback
from multiprocessing.connection import Connection
conn=Connection(int(sys.argv[2]))
if sys.argv[1]=='cu':
 from gpu import depth,plan,fk
else:
 from vision import predict
while True:
 try:k,args=conn.recv()
 except EOFError:break
 try:conn.send((True,globals()[k](*args)))
 except Exception:conn.send((False,traceback.format_exc()))
