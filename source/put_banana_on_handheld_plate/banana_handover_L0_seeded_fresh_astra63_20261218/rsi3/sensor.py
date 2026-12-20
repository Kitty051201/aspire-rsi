import numpy as np,io,urllib.request as u,base64,json
from scipy.spatial.transform import Rotation as R
from PIL import Image
def post(port,path,data):
 return u.urlopen(u.Request('http://127.0.0.1:'+str(port)+path,data,headers={'Content-Type':'application/json'}),timeout=240).read()
def rpc(**x):
 b=io.BytesIO();np.savez(b,**x)
 return dict(np.load(io.BytesIO(post(12418,'/',b.getvalue()))))
def perception(c,q,prompts):
 b=io.BytesIO();Image.fromarray(c.rgb).save(b,'PNG');img=base64.b64encode(b.getvalue())
 cp=c.camera_pose
 p=cp.position; w=cp.quaternion_wxyz
 z=rpc(q=q,depth=c.depth_m,K=c.intrinsics,p=p,w=w)
 y,x=np.indices(c.depth_m.shape)
 pts=(np.stack((x+.5,y+.5,np.ones_like(y)),-1)@np.linalg.inv(c.intrinsics).T*z['clean'][...,None])@R.from_quat(np.roll(w,-1)).as_matrix().T+p
 print('removed',z['removed'],'mapped',z['xyz'].shape)
 pts[z['clean']<=0]=np.nan
 boxes=json.loads(post(12412,'/',img))
 print('boxes',boxes[:5])
 masks={}
 for prompt in prompts:
  results=json.loads(post(12414,'/segment',json.dumps(dict(image_base64=img.decode(),text_prompt=prompt)).encode()))['results']
  masks[prompt]=[]
  for a in results:
   mask=np.frombuffer(base64.b64decode(a['mask_base64']),bool).reshape(a['shape'])
   m=mask&np.isfinite(pts[...,0])
   if m.sum()<12:continue
   print(prompt,round(a['score'],3),m.sum(),np.round(np.percentile(pts[m],[5,50,95],axis=0),3).tolist())
   masks[prompt].append((a['score'],m))
 return pts,z['xyz'],masks,boxes
if __name__=='__main__':
 from host import *
 cfg=json.load(open('cases.json'))[0]
 a,e,d=init(cfg)
 try:
  e.recording=False
  for i in range(0):a._raw_observation=e.step(np.r_[np.zeros(7),-1])[0]
  print(evidence(a,e,d,cfg))
  c=frame(a,cfg,0)[0];Image.fromarray(c.rgb).save('initial.png')
  rs=a.get_robot_state();print(rs)
  q=next(iter(rs.joint_positions.values()))
 finally:a.close()
 pts,xyz,masks,boxes=perception(c,q,['banana','plate','hand','apple'])
