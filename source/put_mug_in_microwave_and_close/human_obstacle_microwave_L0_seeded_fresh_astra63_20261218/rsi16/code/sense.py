import numpy as np,base64,io,requests
from PIL import Image
from scipy.spatial.transform import Rotation as Rot
def export(e,o):
 s=e.native.env.sim;m=s.model;a=s.data
 b=m.body_name2id('robot0_base')
 R=a.body_xmat[b].reshape(3,3).T
 rel=lambda p:R@(p-a.body_xpos[b])
 result=dict(j=o['robot0_joint_pos'].copy(),tcp=rel(o['robot0_eef_pos']),rot=R@Rot.from_quat(o['robot0_eef_quat']).as_matrix(),gap=np.abs(o['robot0_gripper_qpos']).sum())
 for cam in ('agentview','robot0_eye_in_hand'):
  k=m.camera_name2id(cam)
  f=160/np.tan(np.deg2rad(m.cam_fovy[k])/2)
  K=np.array([[f,0,160],[0,f,160],[0,0,1.]])
  p=rel(a.cam_xpos[k])
  q=np.roll(Rot.from_matrix(R@a.cam_xmat[k].reshape(3,3)@np.diag([1,-1,-1])).as_quat(),1)
  near=m.vis.map.znear*m.stat.extent;far=m.vis.map.zfar*m.stat.extent
  z=near/(1-o[cam+'_depth'][::-1].squeeze().astype(float)*(1-near/far))
  result[cam]=dict(z=z,K=K,p=p,q=q,j=result['j'],rgb=o[cam+'_image'][::-1].copy())
 return result
def detect(img):
 buf=io.BytesIO(); Image.fromarray(img).save(buf,'PNG')
 data=base64.b64encode(buf.getvalue()).decode()
 def post(port,prompt):
  r=requests.post('http://127.0.0.1:'+str(port)+'/segment',json={'image_base64':data,'text_prompt':prompt},timeout=120);r.raise_for_status();return r.json()
 boxes=post(12812,'mug. hand. microwave oven. microwave door.')
 print('dino',boxes)
 masks={}
 for prompt in ('mug','hand','microwave oven','microwave door'):
  rows=post(12814,prompt)['results']
  print(prompt,[(round(x['score'],2),np.round(x['box']).tolist()) for x in rows[:3]])
  if rows:
   r=rows[0];masks[prompt]=np.frombuffer(base64.b64decode(r['mask_base64']),dtype=bool).reshape(r['shape'])
 return boxes,masks
if __name__=='__main__':
 import host,pickle
 e,o,c=host.start(0)
 obs=export(e,o);e.close()
 print('self',obs['tcp'],obs['rot'],obs['j'])
 boxes,masks=detect(obs['agentview']['rgb'])
 pickle.dump((obs,boxes,masks),open('rgbd.bin','wb'))
