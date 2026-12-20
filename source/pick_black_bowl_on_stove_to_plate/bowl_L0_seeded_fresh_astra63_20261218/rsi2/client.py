import numpy as np,json,urllib.request,io,base64
from PIL import Image
def send(port,path,b,ctype):
 r=urllib.request.Request('http://127.0.0.1:'+str(port)+'/'+path,data=b,headers={'Content-Type':ctype})
 return urllib.request.urlopen(r,timeout=300).read()
def rpc(mode,**kw):
 b=io.BytesIO();np.savez(b,**kw)
 out=dict(np.load(io.BytesIO(send(12418,mode,b.getvalue(),'application/octet-stream')),allow_pickle=False))
 if 'error' in out:raise RuntimeError(str(out['error']))
 return out
def semantics(rgb):
 b=io.BytesIO(); Image.fromarray(rgb).save(b,format='PNG'); im=base64.b64encode(b.getvalue()).decode()
 def post(port,prompt):return json.loads(send(port,'segment',json.dumps(dict(image_base64=im,text_prompt=prompt)).encode(),'application/json'))
 detections=post(12412,'black bowl. stove. plate. white box. perfume bottle.')
 masks={}
 for label in ('bowl','plate','stove','white box','bottle'):
  masks[label]=[(a['score'],a['box'],np.frombuffer(base64.b64decode(a['mask_base64']),dtype=bool).reshape(a['shape'])) for a in post(12414,label)['results']]
 return detections,masks
if __name__=='__main__':
 d,m=semantics(np.array(Image.open('prep.png')))
 print('dino',d)
 x=np.load('cloud.npy')
 for k,v in m.items():
  for score,b,a in v:
   y=x[a];y=y[np.isfinite(y[:,0])]
   print(k,round(score,2),np.round(b),len(y),np.round(np.percentile(y,[1,50,99],0),3) if len(y) else '-')
 o=dict(np.load('probe.npz'));r=rpc('map',**o)
 xyz=r['x'].reshape(-1,3);xyz=xyz[(xyz[:,2]>.002)&(xyz[:,2]<.5)&(xyz[:,0]>0)&(xyz[:,0]<1.2)]
 print(r['stats'])
 print(rpc('plan',q=o['q'],xyz=xyz,target=r['hand'][:3,3]+[0,0,.08],quat=np.array([0.,1.,0.,0.]))['poses'][-1])
