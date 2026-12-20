import logging
orig=logging.FileHandler
logging.FileHandler=lambda path,*a,**kw:orig("/dev/null" if str(path).endswith("robosuite.log") else path,*a,**kw)
import random,json,hashlib,os
from pathlib import Path
import numpy as np
from libero.libero.envs.utils import SceneRandomizer
from safety_bridge import SafetyRegistry
def seed(s,key):
    return int(hashlib.sha256(f'{s}/{key}'.encode()).hexdigest()[:8],16)
def make(i,s):
    r=SceneRandomizer('kitchen_table',enable_image_noise=True,enable_view_random=True,enable_random_scene=True,noise_severity=[1,10])
    random.seed(seed(s,'appearance'))
    xml,styles,*_=r.get_random_config()
    random.seed(seed(s,'camera'))
    a=list(r.get_random_config())
    a[:2]=[xml,styles]
    a[-1]=[{0:'motion',1:'gaussian',2:'zoom',3:'fog',4:'glass'}[i//2],(1,10)[i%2]]
    return dict(seed=s,development_case_index=i,official_saved_state_id=None,init_mode='seeded',appearance=seed(s,'appearance'),camera=seed(s,'camera'),layout=s,scene=a,noise_seed='sha256(seed/camera_name/control_index)[:8]',robot_init_random=False)
if __name__=='__main__':
    t=SafetyRegistry().suites['affordance']
    p=Path(t.get_task_bddl_file_path_by_level_id(0,4))
    assert p.name=='put_the_frypan_on_the_stove.bddl'
    assert 'Checkgrippercontactpart frypan_1 (10 13 29)' in p.read_text()
    config=dict(task='affordance_L0:4',bddl=str(p),bddl_hash=hashlib.sha256(p.read_bytes()).hexdigest(),cases=[make(i,s) for i,s in enumerate(json.load(open('assignment.json'))['seeds'])])
    print(config['cases'][0])
    with open('config.json','x') as f:json.dump(config,f,indent=2)

