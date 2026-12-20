import io,base64,requests,cv2,numpy as np
from scipy.spatial.transform import Rotation as R
def cu(endpoint,**v):
 b=io.BytesIO();np.savez(b,**v)
 r=requests.post('http://127.0.0.1:12618/'+endpoint,data=b.getvalue(),timeout=220);r.raise_for_status();return dict(np.load(io.BytesIO(r.content)))
def semantic(rgb):
 payload=dict(image_base64=base64.b64encode(cv2.imencode('.png',rgb[:,:,::-1])[1]).decode(),text_prompt='fork')
 r=requests.post('http://127.0.0.1:12612',json=payload,timeout=60);r.raise_for_status();d=r.json()
 r=requests.post('http://127.0.0.1:12614/segment',json=payload,timeout=60);r.raise_for_status();s=r.json()['results']
 print('dino',d,'sam',[(m['score'],m['box']) for m in s])
 return d,[np.frombuffer(base64.b64decode(m['mask_base64']),dtype=bool).reshape(m['shape']) for m in s]
def xyz(a,r,p=''):
 z=r[p+'z'];K=a[p+'K'];v,u=np.indices(z.shape)
 cam=np.dstack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(z)])*z[:,:,None]
 return cam@R.from_quat(np.roll(a[p+'quat'],-1)).as_matrix().T+a[p+'xyz']
if __name__=='__main__':
 a=dict(np.load('check.npz'));r=cu('map',**a)
 d,m=semantic(a['rgb']);print('map',r['stats'],r['scene'].min(0),r['scene'].max(0))
 x=xyz(a,r)
 print('table',np.median(x[280:310,130:240,2]))
 for mask in m:
  valid=mask&(r['z']>0);print('thin',mask.sum(),valid.sum(),np.percentile(x[valid],[1,50,99],axis=0))
  for i in range(195,270,5):
   sub=valid[i:i+5];print(i,sub.sum(),np.median(x[i:i+5][sub],0).round(4))
