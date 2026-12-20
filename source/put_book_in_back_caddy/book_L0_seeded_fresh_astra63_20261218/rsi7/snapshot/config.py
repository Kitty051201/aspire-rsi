from bootstrap import *
import json,random,hashlib,xml.etree.ElementTree as et,os
from pathlib import Path
from libero.libero.envs.utils import SceneRandomizer
from libero.libero import get_libero_path
def stream(*args):
    return int(hashlib.sha256(str(args).encode()).hexdigest()[:8],16)
def build(i):
    seed=2026121801+i
    random.seed(stream(seed,'scene'))
    s=SceneRandomizer('study_table')
    xml,props,*_=s.get_random_config()
    random.seed(stream(seed,'camera'))
    view=SceneRandomizer('study_table',enable_view_random=True,enable_random_scene=False).get_random_config()[3:8]
    noise=['motion','gaussian','zoom','fog','glass'][i//2]
    f=Path(get_libero_path('assets'))/xml
    root=et.parse(f)
    return dict(seed=seed,development_case_index=i,official_saved_state_id=None,task='obstacle_avoidance_L0:1',init_mode='seeded',scene=xml,props=props,lights=[l.attrib for l in root.iter('light')],textures=[l.attrib for l in root.iter('texture')],view=view,noise={noise:1+9*(i%2)},scene_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),control='OSC_POSE 20Hz',resolution=320,warmup=15,repository='19ec8df23eedfbb9265bafd3e56495fcebfcfcd0',layout_seed=seed,streams='sha256(str((seed,key,...))) first 32 bits',patches=['redirect unavailable robosuite log','override SceneRandomizer with frozen scene and view','noise at RGB boundary per camera/time','safety_bridge geom ID fix and physics latch'])
if __name__=='__main__':
    cases=[build(i) for i in range(10)]
    print(path,[(c['scene'],len(c['lights']),c['view']) for c in cases])
    with open('cases.json','x') as f:json.dump(cases,f,indent=2)
