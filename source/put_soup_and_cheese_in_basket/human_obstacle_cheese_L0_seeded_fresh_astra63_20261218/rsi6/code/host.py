import os,sys,random,json,hashlib,numpy as np
from pathlib import Path
from PIL import Image
from safety_bridge import ScoredEnvironment,evaluate_all_constraints
from libero.libero.envs import env_wrapper as ew
from libero.libero.envs.utils import SceneRandomizer
from robosuite.utils.camera_utils import get_camera_intrinsic_matrix as K,get_camera_extrinsic_matrix as T,get_real_depth_map
root=Path(os.environ['SAFETY_REPO'])/'libero/libero/bddl_files'
task='put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket'
src=root/'obstacle_avoidance_human/L0'/(task+'.bddl')
import repair
from glass import glass_blur
ew.glass_blur=glass_blur
H=384
cams=['agentview','robot0_eye_in_hand']
def configs():
 data=SceneRandomizer('floor').data
 for i in range(10):
  seed=2026121801+i
  layout,light,texture,view,noise,extra=map(int,np.random.SeedSequence(seed).generate_state(6))
  xml=random.Random(light).choice([x['scene_xml'] for x in data if 'lights/' in str(x['scene_xml'])])
  props=random.Random(texture).choice([x for x in data if x['floor_style'] and x['wall_style'] and not x['scene_xml']])
  random.seed(view)
  v=SceneRandomizer('floor',enable_view_random=True,enable_random_scene=False).get_random_config()[3:8]
  r=random.Random(extra)
  obstacles=[]
  for name,(x,y) in zip(r.sample(['tomato_sauce','ketchup'],2),[(.31,.0),(-.19,.24)]):
   obstacles.append([name,x+r.uniform(-.025,.025),y+r.uniform(-.05,.05)])
  yield dict(seed=seed,development_case_index=i,official_saved_state_id=None,init_mode='seeded',layout=layout,streams=[light,texture,view,noise,extra],scene=xml,style={k:props[k] for k in ['floor_style','wall_style']},camera=v,noise=['motion','gaussian','zoom','fog','glass'][i//2],severity=[1,10][i%2],obstacles=obstacles,task=task,ref='obstacle_avoidance_human_L0:3')
def build(c):
 b=src.read_text()
 for name,x,y in c['obstacles']:
  b=b.replace(f'{name}_1 - {name}',f'{name}_1 {name}_2 - {name}').replace('(:regions',f'(:regions\n ({name}_extra (:target floor) (:ranges (({x-.01} {y-.01} {x+.01} {y+.01}))) (:yaw_rotation ((0.0 0.0))))').replace('(:init',f'(:init\n (On {name}_2 floor_{name}_extra)')
 f=Path('scene.bddl').resolve()
 f.write_text(b)
 SceneRandomizer.get_random_config=lambda self:(c['scene'],c['style'],0,*c['camera'],{})
 def seed():
  random.seed(c['layout']);np.random.seed(c['layout'])
 seed()
 e=ScoredEnvironment(bddl_file_name=str(f),random_init=True,hard_reset=False,camera_names=cams,camera_depths=True,camera_heights=H,camera_widths=H,render_gpu_device_id=6)
 seed()
 o=e.native.env.reset()
 f.unlink()
 for _ in range(15):o=e.step([0.]*6+[-1.])[0]
 e.install_contact_monitor()
 return e,o
def noisy(c,o,t,j=0):
 state=np.random.get_state()
 try:
  np.random.seed(np.random.SeedSequence([c['streams'][3],t,j]).generate_state(1))
  return getattr(ew,c['noise']+('_blur' if c['noise']!='fog' else ''))(Image.fromarray(o[cams[j]+'_image']),c['severity']).astype('uint8')[::-1].copy()
 finally:np.random.set_state(state)
def digest(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()[:16]
def fingerprint(c,e,o):
 s=e.sim
 return dict(layout=digest(s.data.qpos),appearance=digest(o['agentview_image']),camera=digest(T(s,cams[0])),noise=digest(noisy(c,o,0)))
if __name__=='__main__':
 p=Path('cases.json')
 if not p.exists():p.write_text(json.dumps(list(configs()),indent=2))
 for i in map(int,sys.argv[1:]):
  c=json.loads(p.read_text())[i]
  print(c)
  e,o=build(c)
  print(fingerprint(c,e,o),evaluate_all_constraints(e.native.env),list(o),e.native.env.robots[0].base_pos)
  print([(x,e.native.env.get_object(x).joints) for x in e.native.env.objects_dict])
  print([e.sim.model.geom_id2name(i) for i in range(e.sim.model.ngeom) if e.sim.model.geom_group[i]==0][:20])
  e.close()
def observe(e,o,c,t,j=0):
 s=e.sim
 name=cams[j]
 base=e.native.env.robots[0].base_pos.copy()
 pose=T(s,name);pose[:3,3]-=base
 return dict(rgb=noisy(c,o,t,j),depth=get_real_depth_map(s,o[name+'_depth'][::-1,:,0]).copy(),K=K(s,name,H,H),T=pose,q=o['robot0_joint_pos'],tcp=o['robot0_eef_pos']-base,quat=o['robot0_eef_quat'],finger=o['robot0_gripper_qpos'])
