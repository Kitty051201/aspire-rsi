import numpy as np
def restore(d):
 sim=d.sim; data=sim.data
 log=[]
 for _,name,site in d.parsed_problem['initial_state']:
  if site.startswith('main_table'):continue
  ref=d.object_sites_dict[site].parent_name
  rid=d.obj_body_id[ref]; R=data.body_xmat[rid].reshape(3,3)
  joint=d.get_object(name).joints[0]
  q=data.get_joint_qpos(joint).copy()
  original=q.copy()
  pos=data.get_site_xpos(site)
  q[:2]+=pos[:2]-data.body_xpos[rid,:2]-(R@pos)[:2]
  q[2]=pos[2]+.18
  def touching():
   data.set_joint_qpos(joint,q);sim.forward()
   return any({sim.model.body_rootid[sim.model.geom_bodyid[x.geom1]],sim.model.body_rootid[sim.model.geom_bodyid[x.geom2]]}=={rid,d.obj_body_id[name]} for x in data.contact[:data.ncon])
  print(name,ref,q,pos,rid,d.obj_body_id[name])
  seen=set()
  for _ in range(110):
   if touching():break
   seen.update(tuple(sim.model.body_id2name(sim.model.geom_bodyid[g]) for g in (x.geom1,x.geom2)) for x in data.contact[:data.ncon])
   q[2]-=.002
  else:print(seen);raise ValueError('no support '+name)
  q[2]+=.003;touching()
  log.append(dict(object=name,reason='sampler added world site twice; retain sampled displacement and settle on support',offset=(q[:3]-original[:3]).tolist()))
 return log
def validate(d):
 pairs=set(frozenset([d.sim.model.body_rootid[d.sim.model.geom_bodyid[x.geom1]],d.sim.model.body_rootid[d.sim.model.geom_bodyid[x.geom2]]]) for x in d.sim.data.contact[:d.sim.data.ncon])
 missing=[]
 for _,name,site in d.parsed_problem['initial_state']:
  if site.startswith('main_table'):continue
  ref=d.object_sites_dict[site].parent_name
  if {d.obj_body_id[name],d.obj_body_id[ref]} not in pairs:missing.append(name)
 return missing

