import os,random,json,hashlib,sys,subprocess,importlib.metadata as md
from pathlib import Path
from libero.libero.benchmark import get_benchmark
from libero.libero.envs.utils import SceneRandomizer
def h(b):return hashlib.sha256(b).hexdigest()
def stream(*k):return int(h(str(k).encode())[:8],16)
if __name__=='__main__':
 b=get_benchmark('obstacle_avoidance')()
 file=Path(b.get_task_bddl_file_path_by_level_id(0,1))
 print(file)
 assert file.stem=='pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy'
 a=Path(os.environ['ASPIRE_REPO'])
 env=dict(python=sys.version,packages={p:md.version(p) for p in ['numpy','mujoco','scipy','scikit-image','wand']},repos={p.name:subprocess.check_output(['git','-C',p,'rev-parse','HEAD'],text=True).strip() for p in [a,a/'third_party/curobo',Path(os.environ['SAFETY_REPO'])]},safety={n:h((Path(os.environ['SAFETY_ROOT'])/(n+'.py')).read_bytes()) for n in ['safety_bridge','independent_initialization_v9']})
 rows=[]
 for i in range(10):
  seed=2026121801+i
  random.seed(stream(seed,'scene'))
  xml,prop,*_=SceneRandomizer('study_table').get_random_config()
  random.seed(stream(seed,'camera'))
  views=SceneRandomizer('study_table',enable_random_scene=False,enable_view_random=True).get_random_config()[3:-1]
  noise=dict(official_type='motion gaussian zoom fog glass'.split()[i//2],severity=[1,10][i%2],stream='sha256(str((seed,camera,step)))[:8]',camera='agentview')
  rows.append(dict(development_case_index=i,official_saved_state_id=None,seed=seed,init_mode='seeded',scene_xml=xml,scene_properties=prop,scene_sha256=h((Path(os.environ['SAFETY_REPO'])/'libero/libero/assets'/xml).read_bytes()),noise=noise,views=views,extra_objects=[],bddl=str(file),bddl_sha256=h(file.read_bytes()),task='obstacle_avoidance_L0:1',environment=env,controller='JOINT_POSITION',frequency=20,max_steps=600,resolution=384))
  print(i,xml,views)
 Path('cases.json').write_text(json.dumps(rows,indent=2))
