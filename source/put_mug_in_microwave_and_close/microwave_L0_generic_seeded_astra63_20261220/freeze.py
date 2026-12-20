import random,hashlib,json,os,numpy as np
from libero.libero.benchmark import get_benchmark
from libero.libero.envs.utils import SceneRandomizer
from pathlib import Path
suite=get_benchmark("obstacle_avoidance")()
bddl=Path(suite.get_task_bddl_file_path_by_level_id(0,4))
assert bddl.stem.lower()=="put_the_white_yellow_mug_in_the_microwave_and_close_it",bddl
def stream(s,k):return int(np.random.SeedSequence([s,k]).generate_state(1)[0])
rows=[]
for i,s in enumerate(range(2026121801,2026121811)):
 a=SceneRandomizer("kitchen_table")
 random.seed(stream(s,1))
 xml,prop,*_=a.get_random_config()
 random.seed(stream(s,2))
 v=SceneRandomizer("kitchen_table",enable_view_random=True,enable_random_scene=False).get_random_config()[3:8]
 print(i,xml,v)
 rows.append(dict(seed=s,development_case_index=i,official_saved_state_id=None,init_mode="seeded",extra_objects=[],bddl=str(bddl),bddl_sha256=hashlib.sha256(bddl.read_bytes()).hexdigest(),task_ref="obstacle_avoidance_L0:4",scene_xml=xml,scene_properties=prop,views=v,robot_init_id=0,layout_rng=stream(s,0),appearance_rng=stream(s,1),camera_rng=stream(s,2),noise=dict(official_type="motion gaussian zoom fog glass".split()[i//2],severity=[1,10][i%2],stream=stream(s,3)),version="19ec8df23eedfbb9265bafd3e56495fcebfcfcd0"))
if __name__=="__main__":
 json.dump(rows,open("mapping.draft","w"),indent=2)

