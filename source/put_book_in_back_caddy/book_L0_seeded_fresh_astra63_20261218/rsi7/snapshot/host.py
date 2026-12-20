from config import *
from safety_bridge import ScoredEnvironment,evaluate_all_constraints
import numpy as np
from PIL import Image
cams=['agentview','robot0_eye_in_hand']
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def noisy(c,obs,k,cam):
    x=obs[cam+'_image'][::-1].copy()
    kind,level=next(iter(c['noise'].items()))
    old=np.random.get_state()
    try:
        np.random.seed(stream(c['seed'],cam,k))
        return np.asarray(getattr(w,kind+('_blur' if kind!='fog' else ''))(Image.fromarray(x),level),np.uint8)
    finally:np.random.set_state(old)
def create(i):
    c=json.load(open('cases.json'))[i]
    seed=c['seed']
    random.seed(seed);np.random.seed(seed)
    SceneRandomizer.get_random_config=lambda self:(c['scene'],c['props'],0,*c['view'],{})
    e=ScoredEnvironment(bddl_file_name=path,random_init=True,camera_names=cams,camera_heights=320,camera_widths=320,camera_depths=True,control_freq=20,render_gpu_device_id=6)
    d=e.native.env
    assert d.scene_xml==c['scene']
    e.seed(seed);random.seed(seed)
    o=d.reset()
    f={'layout':digest(d.sim.data.qpos)}
    for _ in range(15):o=e.step(np.r_[np.zeros(6),-1])[0]
    f.update(settled=digest(d.sim.data.qpos),appearance=digest(o['agentview_image']),camera=digest(d.sim.data.cam_xmat),positions=digest(d.sim.data.cam_xpos),rgb=[digest(noisy(c,o,0,cam)) for cam in cams],depth=[digest(o[cam+'_depth']) for cam in cams],predicates=[(p[0],bool(d._eval_predicate(p))) for p in d.parsed_problem['initial_state']],safety=evaluate_all_constraints(d))
    print(i,f['predicates'],f['layout'],f['rgb'][0],flush=True)
    return e,c,o,f
if __name__=='__main__':
    records=[]
    for i in (0,0,1):
        e,c,o,f=create(i)
        records.append(f)
        e.close()
    json.dump(records,open('reproduction.json','w'),indent=2)
    print('mismatch',[k for k in records[0] if records[0][k]!=records[1][k]])
