import numpy as np,io,json,base64,urllib.request,urllib.error
from PIL import Image
from cap_harness.providers.wire import encode_numpy as enc,decode_numpy as dec
def api(path,x,port=12418):
    b=x if isinstance(x,bytes) else json.dumps(x,default=lambda a:a.tolist()).encode()
    req=urllib.request.Request(f'http://127.0.0.1:{port}/'+path,data=b,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=240) as r:return json.load(r)
def process(o):
    r=api('map',dict(depth=enc(o['depth']),T=o['T'],K=o['K'],q=o['q']))
    z=dec(r['depth'])
    T=o['T']
    h,w=z.shape
    uv=np.stack([*np.indices((h,w))[::-1],np.ones((h,w))],axis=-1)
    pts=(uv@np.linalg.inv(o['K']).T*z[:,:,None])@T[:3,:3].T+T[:3,3]
    pts[z<=0]=np.nan
    cloud=dec(r['cloud'])
    print('map',r['removed'],r['filtered'],cloud.shape,'FK',r['fk'],'tcp',o['tcp'],flush=True)
    return pts,cloud
def detect(o):
    b=io.BytesIO();Image.fromarray(o['rgb']).save(b,format='PNG')
    data=base64.b64encode(b.getvalue())
    d=api('',data,12412)
    print('dino',d,flush=True)
    for name in ['banana','plate','hand']:
        masks=api('segment',dict(image_base64=data.decode(),text_prompt=name),12414)['results']
        print(name,[(v['score'],v['box']) for v in masks],flush=True)
        yield name,d,masks
