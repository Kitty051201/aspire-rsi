import io,urllib.request
import numpy as np
from scipy.spatial.transform import Rotation
def rpc(port,**kw):
 b=io.BytesIO();np.savez(b,**kw)
 with urllib.request.urlopen(f'http://127.0.0.1:{port}',data=b.getvalue(),timeout=240) as r:return dict(np.load(io.BytesIO(r.read())))
def sense(cam,q):
 p=cam.camera_pose
 r=rpc(12418,q=q,rgb=cam.rgb,depth=cam.depth_m,K=cam.intrinsics,pos=p.position,quat=p.quaternion_wxyz)
 v,u=np.indices(cam.depth_m.shape)
 pts=(np.stack([u+.5,v+.5,np.ones_like(v)],-1)@np.linalg.inv(cam.intrinsics).T*r['depth'][...,None])@Rotation.from_quat(np.roll(p.quaternion_wxyz,-1)).as_matrix().T+p.position
 r['pts']=pts
 return r
def detect(rgb):
 rgb=np.uint8(np.clip((rgb.astype(float)/255)**.58*255,0,255))
 a=rpc(12412,rgb=rgb);b=rpc(12414,rgb=rgb)
 print('dino',a,'sam',b['scores'],flush=True)
 return a,b

