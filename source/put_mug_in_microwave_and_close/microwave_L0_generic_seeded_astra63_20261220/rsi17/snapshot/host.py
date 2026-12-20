import os,json,random,hashlib,numpy as np,torch
import safety_bridge as bridge
from libero.libero.envs import env_wrapper as W
from libero.libero.envs.utils import SceneRandomizer
from independent_initialization_v9 import initialize
from PIL import Image
from robosuite.utils.camera_utils import get_camera_intrinsic_matrix,get_camera_extrinsic_matrix,get_real_depth_map
from pathlib import Path
N=320
cams=['agentview','robot0_eye_in_hand']
def digest(*vs):
 return hashlib.sha256(b''.join(np.asarray(v).tobytes() for v in vs)).hexdigest()[:24]
def begin(i):
 row=json.load(open('mapping.json'))[i]
 seed=row['layout_rng']
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 SceneRandomizer.get_random_config=lambda self:(row['scene_xml'],row['scene_properties'],0,*row['views'],{})
 e=bridge.ScoredEnvironment(bddl_file_name=row['bddl'],random_init=True,camera_names=cams,camera_heights=N,camera_widths=N,camera_depths=True,render_gpu_device_id=4,control_freq=20,horizon=1000)
 e.seed(seed)
 o=e.native.env.reset()
 e,o,fp,init=initialize(row,bridge,(e,o,{}))
 e.install_contact_monitor()
 e.recording=True
 return row,e,o,init
def capture(row,e,o,t,j):
 c=cams[j];s=e.native.env.sim
 rgb=o[c+'_image'];n=row['noise'];k=n['official_type']
 state=np.random.get_state()
 try:
  np.random.seed(np.random.SeedSequence([n['stream'],j,t]).generate_state(1)[0])
  im=getattr(W,k if k=='fog' else k+'_blur')(Image.fromarray(rgb),n['severity']).astype('uint8')
 finally:np.random.set_state(state)
 return im[::-1].copy(),get_real_depth_map(s,o[c+'_depth'][::-1].squeeze()),get_camera_intrinsic_matrix(s,c,N,N),get_camera_extrinsic_matrix(s,c)
def check(e):
 d=e.native.env;s=d.sim;m=s.model
 def rows():return [[r['native_violated'],r['violated']] for r in bridge.evaluate_all_constraints(d)]
 result={'separated':rows()}
 assert not any(any(x) for x in result['separated'])
 name='bottle_of_dish_soap_1'
 j=d.get_object(name).joints[0]
 q=s.data.get_joint_qpos(j).copy()
 gid=next(g for g in range(m.ngeom) if 'finger' in (m.geom_id2name(g) or '') and m.geom_group[g]==0)
 def insert():
  q2=q.copy();q2[:3]+=s.data.geom_xpos[gid]-s.data.geom_xpos[m.geom_name2id(d.get_object(name).contact_geoms[0])]
  s.data.set_joint_qpos(j,q2);s.forward()
 insert()
 result['contact']=rows()
 assert any(v[1] for v in result['contact'])
 s.data.set_joint_qpos(j,q);s.forward()
 # Inject a single isolated contact into the real substep monitor and restore before the next substep.
 hook=s.step
 raw=next(c for c in hook.__closure__ if callable(c.cell_contents))
 step=raw.cell_contents
 def pulse():
  if e.physics_substep==1:insert()
  else:
   if e.physics_substep==2:s.data.set_joint_qpos(j,q);s.forward()
   step()
 raw.cell_contents=pulse
 e.step([0.]*6+[-1.])
 result.update(first=e.first_substep,final=rows(),latched=e.violated)
 assert e.violated and e.first_substep==2 and not any(v[1] for v in rows()),result
 return result
if __name__=='__main__':
 reports=[]
 for i in (0,0,1):
  row,e,o,init=begin(i)
  try:
   m=e.native.env.sim.model
   obs=[capture(row,e,o,0,j) for j in range(2)]
   r=dict(layout=init['layout_fingerprint'],appearance=digest(m.tex_rgb if hasattr(m,'tex_rgb') else m.tex_data,m.light_pos,m.light_diffuse),images=[digest(*a[:2]) for a in obs],calibration=[digest(*a[2:]) for a in obs])
   print(r,flush=True)
   assert digest(*capture(row,e,o,0,0)[:2])==r['images'][0]
   if not reports:
    scoring=check(e);print(scoring,flush=True)
   reports.append(r)
  finally:e.close()
 assert reports[0]==reports[1] and all(reports[0][k]!=reports[2][k] for k in reports[0])
 json.dump(dict(replicates=reports,scoring=scoring),open('checks.json','w'),indent=2)


