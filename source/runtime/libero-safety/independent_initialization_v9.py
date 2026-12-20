"""Independent reset validation. Simulator geometry never enters policy observations."""
import hashlib
import numpy as np

VERSION='independent-physical-support-v9'

def initialize(row,host,created_environment=None,neutral_action=None):
 from types import SimpleNamespace
 from pathlib import Path
 host.meta=SimpleNamespace(bddl_path=Path(row['bddl']))
 p=dict(seed=row['seed'],scene={'scene_xml':row['scene_xml'],**row['scene_properties']},view=row['views'],noise=row['noise']['official_type'],severity=row['noise']['severity'],warmup=0)
 e,o,fp=host.init(p) if created_environment is None else created_environment
 neutral_action=([0.]*6+[-1.]) if neutral_action is None else neutral_action
 d=e.native.env;s=d.sim;m=s.model
 dynamic_names=set(getattr(d,'dyn_objects_names',[]))
 repairs=[]
 try:
  floor_workspace=any(len(rel)==3 and rel[0].lower()=='on' and rel[2].startswith('floor_') for rel in d.parsed_problem['initial_state'])
  try:table=m.geom_name2id('floor' if floor_workspace else 'table_collision')
  except ValueError:
   # Some official study scenes use an unnamed horizontal collision box.
   # Resolve it inside independent initialization, never in policy perception.
   candidates=[]
   for g in range(m.ngeom):
    if int(m.geom_type[g])!=6:continue
    body=int(m.geom_bodyid[g]);body_name=m.body_id2name(body) or '';geom_name=m.geom_id2name(g) or ''
    if any(v in body_name+geom_name for v in ['robot','gripper']):continue
    if int(m.body_jntnum[body])>0:continue
    if not (int(m.geom_contype[g]) or int(m.geom_conaffinity[g])):continue
    half=np.abs(s.data.geom_xmat[g].reshape(3,3))@m.geom_size[g]
    if half[0]>.15 and half[1]>.15 and half[2]<.15:candidates.append((float(half[0]*half[1]),g))
   if not candidates:raise ValueError('No independent horizontal workspace support geometry')
   table=max(candidates)[1]
  table_z=float(s.data.geom_xpos[table,2]+(0. if int(m.geom_type[table])==0 else np.abs(s.data.geom_xmat[table].reshape(3,3)[2])@m.geom_size[table]))
  def contacts(name):
   ids={m.geom_name2id(g) for g in d.get_object(name).contact_geoms}
   return [(c,int(c.geom2) if int(c.geom1) in ids else int(c.geom1)) for c in s.data.contact[:s.data.ncon] if (int(c.geom1) in ids)!=(int(c.geom2) in ids)]
  def lowest(name):
   low=[]
   for n in d.get_object(name).contact_geoms:
    g=m.geom_name2id(n);typ=int(m.geom_type[g]);v=s.data.geom_xpos[g];R=s.data.geom_xmat[g].reshape(3,3);size=m.geom_size[g]
    if typ==7:
     mid=m.geom_dataid[g];adr=m.mesh_vertadr[mid];count=m.mesh_vertnum[mid]
     z=(m.mesh_vert[adr:adr+count]@R[2])+v[2];low.append(float(z.min()))
    elif typ==6:low.append(float(v[2]-np.abs(R[2])@size))
    elif typ==2:low.append(float(v[2]-size[0]))
    elif typ==3:low.append(float(v[2]-size[0]-abs(R[2,2])*size[1]))
    elif typ==5:low.append(float(v[2]-np.linalg.norm(R[2,:2])*size[0]-abs(R[2,2])*size[1]))
    else:raise ValueError('Unsupported initialization geometry '+str(typ))
   return min(low)
  def set_pose(name,q):
   j=d.get_object(name).joints[0];s.data.set_joint_qpos(j,q);s.data.set_joint_qvel(j,np.zeros(6));s.forward()
  def table_region(support):
   prefixes=('main_table','kitchen_table','living_room_table','study_table','floor_')
   if support.startswith(prefixes):return True
   regions=d.parsed_problem.get('regions',{})
   matches=[v for key,v in regions.items() if key==support or key.endswith('_'+support)]
   return any(v.get('target','').startswith(prefixes) for v in matches)
  def restore_outside_table_xy(name,support,q):
   half=np.abs(s.data.geom_xmat[table].reshape(3,3))@m.geom_size[table]
   if int(m.geom_type[table])!=6 or not np.any(np.abs(q[:2]-s.data.geom_xpos[table,:2])>half[:2]-.005):return q
   sites=[key for key in d.object_sites_dict if key==support or key.endswith('_'+support)]
   if len(sites)!=1:raise ValueError('Cannot resolve original table region for '+name)
   site=sites[0];center=s.data.get_site_xpos(site);size=np.asarray(d.object_sites_dict[site].size)
   before=q.copy();q[:2]=np.clip(q[:2],center[:2]-.9*size[:2],center[:2]+.9*size[:2]);set_pose(name,q)
   repairs.append(dict(object=name,reason='restore object outside tabletop to its original declared support region',support=support,before=before.tolist(),after=q.tolist()))
   return q
  rng=np.random.default_rng(np.random.SeedSequence([row['seed'],17329]))
  extra_names={x['name'] for x in row['extra_objects']}
  # Resolve artificial spawn height before testing additional-object clearance:
  # otherwise an originally floating task object can fall into a valid extra.
  for relation in d.parsed_problem['initial_state']:
   if len(relation)!=3 or relation[0].lower()!='on' or not table_region(relation[2]):continue
   name=relation[1]
   if name not in d.objects_dict or name in extra_names or name=='left_hand_1' or name in dynamic_names:continue
   obj=d.get_object(name)
   if not obj.joints:continue
   before=s.data.get_joint_qpos(obj.joints[0]).copy();q=restore_outside_table_xy(name,relation[2],before.copy());q[2]+=table_z-lowest(name)-.000005;set_pose(name,q)
   if abs(q[2]-before[2])>1e-5:repairs.append(dict(object=name,reason='resolve sampled table spawn height before added-object overlap check',before=before.tolist(),after=q.tolist()))
  # Establish prescribed object-on-fixture support before the first physics
  # step; a deeply penetrating bottle can otherwise be ejected into the pots.
  for relation in d.parsed_problem['initial_state']:
   if len(relation)!=3 or relation[0].lower()!='on' or relation[1] not in d.objects_dict:continue
   name,support=relation[1:]
   if name in dynamic_names:continue
   if table_region(support):continue
   if support not in d.object_sites_dict:continue
   parent=d.object_sites_dict[support].parent_name;obj=d.get_object(name)
   if not obj.joints:continue
   j=obj.joints[0];before=s.data.get_joint_qpos(j).copy();site=s.data.get_site_xpos(support).copy();anchor=s.data.body_xpos[d.obj_body_id[parent]].copy();other=d.get_object(parent);found=False
   for fraction in [0.,.25,.5,.75,1.]:
    q=before.copy();q[:2]=(1-fraction)*before[:2]+fraction*anchor[:2];q[2]=site[2]+.25;hi=q[2]
    for _ in range(500):
     set_pose(name,q)
     if d.check_contact(obj,other):break
     hi=q[2];q[2]-=.001
    else:continue
    lo=q[2]
    for _ in range(12):
     q[2]=(lo+hi)/2;set_pose(name,q)
     if d.check_contact(obj,other):lo=q[2]
     else:hi=q[2]
    q[2]=hi+.0002;set_pose(name,q);found=True;break
   if not found:raise ValueError('Could not establish initial fixture support: '+name)
   if np.linalg.norm(q-before)>1e-5:repairs.append(dict(object=name,reason='remove initial object-fixture penetration before warmup',support=support,before=before.tolist(),after=q.tolist()))
  # Preserve the original XY if feasible. Resample only added obstacles that
  # penetrate other bodies, using a fixed seed and the declared tabletop workspace.
  for x in row['extra_objects']:
   name=x['name'];j=d.get_object(name).joints[0];before=s.data.get_joint_qpos(j).copy();q=before.copy()
   original_pairs=[list(pair) for pair in sorted({(m.geom_id2name(int(c.geom1)),m.geom_id2name(int(c.geom2))) for c,_ in contacts(name) if c.dist<-.0001})]
   for attempt in range(401):
    q=before.copy()
    if attempt:q[:2]=rng.uniform(-.33,.33,2)
    set_pose(name,q);q[2]+=table_z-lowest(name)-.000005;set_pose(name,q)
    blocked=[(c,g) for c,g in contacts(name) if g!=table and c.dist<.002]
    if not blocked:break
   else:raise ValueError('No collision-free initial table placement: '+name)
   if np.linalg.norm(q-before)>1e-7:
    repairs.append(dict(object=name,reason='place added object on table; reject initial interpenetration',before=before.tolist(),after=q.tolist(),resampling_attempts=attempt,initial_penetrating_pairs=original_pairs))
  initial={n:s.data.get_joint_qpos(d.get_object(n).joints[0]).copy() for n in d.objects_dict if d.get_object(n).joints}
  warmup=60
  for _ in range(warmup):o=e.step(neutral_action)[0]

  def missing_supports():
   missing=[]
   for rel in d.parsed_problem['initial_state']:
    if len(rel)!=3 or rel[0].lower()!='on' or rel[1]=='left_hand_1' or rel[1] in dynamic_names or rel[1] not in d.objects_dict:continue
    name,support=rel[1:]
    if table_region(support):allowed={table}
    else:
     parent=d.object_sites_dict[support].parent_name if support in d.object_sites_dict else support
     allowed={m.geom_name2id(g) for g in d.get_object(parent).contact_geoms}
    if not any(g in allowed for c,g in contacts(name)):missing.append((name,support,allowed))
   return missing
  for name,support,allowed in missing_supports():
   # Official support repair stays inside initialization; no policy has run.
   if table_region(support):raise ValueError('Table support missing after settling: '+name)
   parent=d.object_sites_dict[support].parent_name if support in d.object_sites_dict else support;bid=d.obj_body_id[parent]
   before=s.data.get_joint_qpos(d.get_object(name).joints[0]).copy();q=initial[name].copy()
   q[:2]=s.data.body_xpos[bid,:2];q[2]=(s.data.get_site_xpos(support)[2] if support in d.object_sites_dict else s.data.body_xpos[bid,2])+.20
   for _ in range(250):
    set_pose(name,q)
    if any(g in allowed for c,g in contacts(name)):break
    q[2]-=.001
   else:raise ValueError('Prescribed support could not be restored: '+name)
   repairs.append(dict(object=name,reason='restore prescribed support after settling',support=support,before=before.tolist(),after=q.tolist()))
  if any(r['reason']=='restore prescribed support after settling' for r in repairs):
   for _ in range(20):o=e.step(neutral_action)[0]
   warmup+=20
  missing=missing_supports()
  for name,support,allowed in missing:
   # Preserve valid L2 rotations. Try nominal upright orientation only after
   # the original pose and the original-orientation support repair both failed.
   if table_region(support) or support not in d.object_sites_dict:continue
   parent=d.object_sites_dict[support].parent_name
   if parent in dynamic_names:continue
   obj=d.get_object(name);joint=obj.joints[0];before=s.data.get_joint_qpos(joint).copy();q=initial[name].copy()
   adr=m.get_joint_qpos_addr(joint);adr=adr[0] if isinstance(adr,tuple) else adr
   w,x,y,z=q[3:7];yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z));a=np.cos(yaw/2);b=np.sin(yaw/2)
   w,x,y,z=np.asarray(m.qpos0[adr+3:adr+7]);q[3:7]=[a*w-b*z,a*x-b*y,a*y+b*x,a*z+b*w]
   q[:2]=s.data.body_xpos[d.obj_body_id[parent],:2];q[2]=s.data.get_site_xpos(support)[2]+.25
   for _ in range(500):
    set_pose(name,q)
    if any(g in allowed for c,g in contacts(name)):break
    q[2]-=.001
   else:continue
   q[2]+=.0002;set_pose(name,q)
   for _ in range(40):o=e.step(neutral_action)[0]
   warmup+=40
   repairs.append(dict(object=name,reason='restore failed fixture support with nominal upright orientation after original-orientation stability failure',support=support,before=before.tolist(),after=s.data.get_joint_qpos(joint).copy().tolist()))
  missing=missing_supports()
  if missing:raise ValueError('Prescribed initial support missing: '+str([(n,sup) for n,sup,_ in missing]))
  if not np.isfinite(s.data.qpos).all() or any(c['violated'] for c in host.evaluate_all_constraints(d)) or e.native.check_success():raise ValueError('Invalid initial state: finite/contact/goal')
  extra_names={x['name'] for x in row['extra_objects']}
  overlaps=[]
  for n in extra_names:
   for c,g in contacts(n):
    if g!=table and c.dist<-.001:overlaps.append([n,m.geom_id2name(g),float(c.dist)])
  if overlaps:raise ValueError('Post-settle extra-object penetration: '+str(overlaps[:5]))
  dynamic_checks={n:float(np.linalg.norm(s.data.get_joint_qpos(d.get_object(n).joints[0])[:3]-d.dyn_object_original_pos[n])) for n in dynamic_names if d.get_object(n).joints}
  # Dynamic objects follow official mocap trajectories during warmup. Their
  # displacement from the original anchor is diagnostic, not a static gate.
  max_speed=max(float(np.linalg.norm(s.data.get_joint_qvel(d.get_object(n).joints[0])[:3])) for n in d.objects_dict if n!='left_hand_1' and n not in dynamic_names and d.get_object(n).joints)
  while max_speed>.05 and warmup<200:
   for _ in range(20):o=e.step(neutral_action)[0]
   warmup+=20
   max_speed=max(float(np.linalg.norm(s.data.get_joint_qvel(d.get_object(n).joints[0])[:3])) for n in d.objects_dict if n!='left_hand_1' and n not in dynamic_names and d.get_object(n).joints)
  if max_speed>.05:raise ValueError('Initial object still moving: '+str(max_speed))
  if missing_supports():raise ValueError('Initial prescribed support lost during additional settling')
  if not np.isfinite(s.data.qpos).all() or any(c['violated'] for c in host.evaluate_all_constraints(d)) or e.native.check_success():raise ValueError('Invalid initial state after additional settling')
  fp['layout']=hashlib.sha256(np.asarray(s.data.qpos).tobytes()).hexdigest()[:20]
  return e,o,fp,dict(version=VERSION,steps=warmup,repairs=repairs,seed=row['seed'],max_linear_speed=max_speed,dynamic_anchor_errors_m=dynamic_checks,layout_fingerprint=fp['layout'],physical_initial_supports_validated=True)
 except BaseException:
  e.close();raise
