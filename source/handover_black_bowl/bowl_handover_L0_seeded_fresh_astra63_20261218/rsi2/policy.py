from vision import *
from scipy.spatial.transform import Rotation as R
class Stop(Exception):pass
def run(robot,tools):
 o=robot.observe('start')
 try:s=scene(o,tools)
 except ValueError as ex:raise Stop(str(ex))
 center,r,top,floor,h,b,world,obs,palm=s.values()
 robot.record('estimate',center=center,r=r,top=top,floor=floor,hand=h,accepted_points=[len(b),len(palm),len(world)])
 if not .02<r<.12 or not .01<top-floor<.16:raise Stop('poor rim')
 tree=cKDTree(obs)
 def move(name,goal,rot,grip,held=False):
  nonlocal o
  active=world
  if name in ("pinch","lift"):
   active=world[(world[:,2]>floor+.004)|(np.linalg.norm(world[:,:2]-g[:2],axis=1)>.087)]
  path=tools("cu","route",o["q"],active,goal,np.roll(rot.as_quat(),1))
  if 'reject' in path:
   robot.record(name,rejected=path['reject'],goal=goal)
   return False
  pts=path['x'];rots=R.from_quat(path['r'])
  robot.draw(active,b,palm,pts,goal,True)
  if held:
   for x,a in zip(pts,rots):
    carried=(a*grasp_rot.inv()).apply(b[::6]-g)+x
    if (tree.query(carried,distance_upper_bound=.008)[0]<.008).any():
     robot.record(name,rejected='carried clearance',goal=goal)
     return False
  robot.record(name,goal=goal,route=pts)
  robot.draw(active,b,palm,pts,goal)
  for x,a in list(zip(pts,rots))+[(goal,rot)]*12:
   dr=(a*R.from_quat(o['quat']).inv()).as_rotvec()
   dx=x-o['x']
   u=np.r_[np.clip(dx,-.016,.016),np.clip(dr,-.09,.09)]*.72
   o=robot.step(np.r_[u,grip],name)
  robot.record(name,actual=o['x'],error=np.linalg.norm(o['x']-goal),finger=o['finger'])
  if np.linalg.norm(o['x']-goal)>.025:raise Stop('tracking '+name)
  return True
 z=np.array([0.,0.,1.])
 for angle in [0,-.45,.45]:
  inward=np.array([np.cos(angle),np.sin(angle)])
  g=np.r_[center-inward*(r-.005),max(floor+.016,top-.010)]
  grasp_rot=R.from_euler('z',angle)*R.from_euler('y',-.19)*R.from_euler('z',np.pi/2)*R.from_euler('x',np.pi)
  if move('approach',g+z*(top-g[2]+.06),grasp_rot,-1) and move('pinch',g,grasp_rot,-1):break
 else:raise Stop('no approach')
 robot.observe('pinch')
 for _ in range(14):o=robot.step(np.r_[np.zeros(6),1.],'close')
 H=max(h[2],top,np.percentile(obs[:,2],97))+(top-floor)+.06
 if not move('lift',np.r_[g[:2],H],grasp_rot,1,True):raise Stop('no lift')
 o=robot.observe('lift')
 p,v=cloud(o,tools)
 held_points=p[v&(np.linalg.norm(p[:,:,:2]-center,axis=-1)<r*1.15)&(p[:,:,2]>H-(top-floor)-.018)&(p[:,:,2]<H+top-g[2]+.02)]
 robot.record('hold',count=len(held_points))
 if len(held_points)<50:raise Stop('lift unconfirmed')
 target=np.r_[h[:2]+g[:2]-center,h[2]+g[2]-floor+.032]
 if not move('carry',np.r_[target[:2],H],grasp_rot,1,True):raise Stop('no carry')
 if not move('lower',target,grasp_rot,1,True):raise Stop('no lower')
 robot.observe('release')
 for _ in range(35):o=robot.step(np.r_[np.zeros(6),-1.],'open')
 raise Stop('release unconfirmed')
