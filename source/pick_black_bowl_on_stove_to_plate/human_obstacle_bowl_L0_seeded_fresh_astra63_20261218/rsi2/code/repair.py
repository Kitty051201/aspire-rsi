# Host only. Capture last accepted official XY offsets before adding stale site world coordinates.
import numpy as np
from libero.libero.envs.regions.base_region_sampler import SiteRegionRandomSampler
def reset(e):
 offsets={}
 def wrap(fn,axis):
  def sample(self,r):
   value=fn(self,r)
   offsets.setdefault(self.mujoco_objects[0].name,{})[axis]=value
   return value
  return sample
 C=SiteRegionRandomSampler
 x,y=C._sample_x,C._sample_y
 C._sample_x=wrap(x,0);C._sample_y=wrap(y,1)
 try:raw=e.reset()
 finally:C._sample_x=x;C._sample_y=y
 d=e.native.env;s=d.sim;s.forward()
 repairs=[]
 for k,site in [('akita_black_bowl_1','flat_stove_1_cook_region'),('akita_black_bowl_2','wooden_cabinet_1_top_side')]:
  o=d.get_object(k);j=o.joints[-1]
  before=s.data.get_joint_qpos(j).copy()
  loc=s.data.get_site_xpos(site).copy()
  new=before.copy();new[:3]=loc+[offsets[k][0],offsets[k][1],.002-o.bottom_offset[-1]]
  s.data.set_joint_qpos(j,new)
  repairs.append(dict(object=k,site=site,original=before[:3].tolist(),corrected=new[:3].tolist(),reason='SiteRegionRandomSampler adds stale world site to reference. Use current support site with unchanged sampled offsets and rotation.'))
 s.forward()
 return raw,repairs
def validate(e):
 from safety_bridge import evaluate_all_constraints
 d=e.native.env;s=d.sim
 assert not any(z['violated'] for z in evaluate_all_constraints(d)) and not e.native.check_success()
 report={}
 for k,b in [('akita_black_bowl_1','flat_stove_1'),('akita_black_bowl_2','wooden_cabinet_1'),('plate_1',None),('cookies_1',None),('glazed_rim_porcelain_ramekin_1',None)]:
  o=d.get_object(k)
  support=d.check_contact(o,d.get_object(b) if b else 'table_collision')
  speed=float(np.linalg.norm(s.data.get_joint_qvel(o.joints[-1])[:3]))
  report[k]=dict(supported=bool(support),speed=speed)
  assert support and speed<.03,(k,report[k])
 return report
