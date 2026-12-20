import numpy as np, json,io,urllib.request,base64
from PIL import Image
def rpc(url,**args):
 b=io.BytesIO();np.savez(b,**args)
 return dict(np.load(io.BytesIO(urllib.request.urlopen('http://127.0.0.1:12418/'+url,b.getvalue(),timeout=240).read())))
def segment(rgb):
 b=io.BytesIO();Image.fromarray(rgb).save(b,format='PNG')
 def detect(port,query):
  data=json.dumps(dict(image_base64=base64.b64encode(b.getvalue()).decode(),text_prompt=query)).encode()
  return json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:%s/segment'%port,data,{'Content-Type':'application/json'}),timeout=120))
 boxes=detect(12412,'book. desk organizer. bottle. hand. mug.')
 print('dino',boxes)
 out={}
 for k in ['book','desk organizer','bottle','hand','mug']:
  m=[]
  for d in detect(12414,k)['results'][:4]:
   if d['score']<.10:continue
   mask=np.frombuffer(base64.b64decode(d['mask_base64']),bool).reshape(d['shape'])
   print(k,round(d['score'],3),np.round(d['box']),mask.sum())
   m.append((mask,d['score']))
  out[k]=m
 return boxes,out
if __name__=='__main__':
 a=dict(np.load('input.npz'))
 b,m=segment(a['rgb'])
 y=rpc('depth',**a)
 for k,g in m.items():
  if g:print(k,'kept',np.mean(y['depth'][g[0][0]]>0))
 np.savez('filter.npz',**y)
