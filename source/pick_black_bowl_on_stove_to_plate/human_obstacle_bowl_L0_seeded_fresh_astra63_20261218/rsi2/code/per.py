import io,json,urllib.request,urllib.error,base64,numpy as np
from PIL import Image
from cap_harness.providers.wire import encode_numpy as enc,decode_numpy as dec
def call(p,data):
 try:
  with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:126'+p,json.dumps(data).encode(),{'Content-Type':'application/json'}),timeout=150) as r:return json.load(r)
 except urllib.error.HTTPError as e:
  print(e.code,e.read()[:450]);raise
def depth(o,k='ext'):
 c=o[k]
 a=call('18/depth',dict(dep=enc(c['dep']),q=o['q'].tolist(),K=c['K'].tolist(),pose=c['pose'].tolist()))
 z=dec(a.pop('depth'));pts=dec(a.pop('scene'))
 print('mapping',a,len(pts))
 y,x=np.indices(z.shape)
 cloud=(np.stack([x,y,np.ones_like(y)],-1)@np.linalg.inv(c['K']).T*z[...,None])@c['pose'][:3,:3].T+c['pose'][:3,3]
 cloud[z<=0]=np.nan
 return cloud,pts
def detect(im):
 b=io.BytesIO();Image.fromarray(im).save(b,format='PNG')
 req=lambda p:dict(image_base64=base64.b64encode(b.getvalue()).decode(),text_prompt=p)
 ds=call('12/',req('black bowl. stove. white plate. human hand. bottle. cabinet.'))
 print('dino',[(d['label'],round(d['score'],2),np.round(d['box']).tolist()) for d in ds[:18]])
 masks=[]
 for name in ['bowl','plate','stove','human hand','bottle']:
  for d in call('14/segment',req(name))['results'][:5]:
   if d['score']<.06:continue
   m=np.frombuffer(base64.b64decode(d.pop('mask_base64')),bool).reshape(d['shape'])
   masks.append((name,d['score'],m,d['box']))
 return ds,masks
