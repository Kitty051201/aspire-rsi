import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
def fk(q):
 T=np.eye(4)
 for j,a,d,b in zip(q,[0,0,0,.0825,-.0825,0,.088],[.333,0,.316,0,.384,0,0],[0,-1,1,1,-1,1,1]):
  T[:3,3]+=T[:3,:3]@[a,0,0]
  T[:3,:3]=T[:3,:3]@Rotation.from_euler('XZ',[b*np.pi/2,j]).as_matrix()
  T[:3,3]+=T[:3,2]*d
 return T[:3,3]+T[:3,2]*.2004
def movie(video,out,obs,reports):
 v=video(out/'planning.mp4',640)
 def pix(x):return tuple((np.array([100,320])+np.array([580,510])*[x[0],x[1]-.45*x[2]]).astype(int))
 for r in reports[1:]:
  if r['stage']+'_route' not in obs:continue
  im=Image.new('RGB',(640,640),'#12202d');d=ImageDraw.Draw(im)
  for x,m in zip(obs['perception_cloud'],obs['perception_mask']):
   d.point(pix(x),'orange' if m and r['stage'].startswith('grasp') else '#7897a8')
  path=[pix(fk(q)) for q in obs[r['stage']+'_route']]
  d.text((20,18),f"Cached RGB-D step 0 | {r['stage']} at {r['step']} | accepted TCP route | no pending routes")
  d.text((20,42),'Blue: physical map | orange: allowed contact | no separate TCP exclusions')
  x,y=pix(r['goal']);d.ellipse([x-6,y-6,x+6,y+6],fill='yellow')
  for i in range(2,len(path)+1):
   d.line(path[:i],fill='cyan',width=3);v.stdin.write(im.tobytes())
 v.stdin.close();assert v.wait()==0

