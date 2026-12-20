import os,json,random,hashlib,sys
import numpy as np
from pathlib import Path
from xml.etree import ElementTree as ET
from safety_bridge import ScoredEnvironment
from libero.libero.envs import bddl_base_domain as bd
from libero.libero.envs.utils import SceneRandomizer
from robosuite.utils.camera_utils import get_real_depth_map,get_camera_extrinsic_matrix,get_camera_intrinsic_matrix
ROOT=Path(os.environ['SAFETY_REPO'])/'libero/libero'
TASK='pour_the_water_in_the_classic_blue_mug_to_the_bowl'
BDDL=ROOT/('bddl_files/affordance/L0/'+TASK+'.bddl')
HOME=Path(__file__).resolve().parent.parent
N=512
def sha(a):return hashlib.sha256(a).hexdigest()
def stream(seed,name):return int(sha(f'{seed}:{name}'.encode())[:8],16)
def freeze():
    f=HOME/'config.json'
    assert not f.exists()
    pool=SceneRandomizer('living_room_table',enable_view_random=True,enable_random_scene=False)
    rows=[]
    for i in range(10):
        seed=2026121801+i
        choose=lambda k: random.Random(stream(seed,k)).choice([x for x in pool.data if k in x['scene_xml']])
        tex=choose('liv_table_')
        light=choose('/lights/')
        random.seed(stream(seed,'camera'))
        cam=pool.get_random_config()[3:8]
        rows.append(dict(development_case_index=i,seed=seed,init_mode='seeded',official_saved_state_id=None,texture=tex,light=light,camera=cam,noise={['motion','gaussian','zoom','fog','glass'][i//2]:[1,10][i%2]},official_task_ref='affordance_L0:3',task=TASK,bddl=sha(BDDL.read_bytes()),commit='19ec8df23eedfbb9265bafd3e56495fcebfcfcd0',controller='JOINT_POSITION',hz=20,resolution=N,limit=600))
    f.write_text(json.dumps(rows,indent=2))
def create(i):
    c=json.loads((HOME/'config.json').read_text())[i]
    seed=c['seed']
    tx=c['texture']
    lights=ET.parse(ROOT/'assets'/c['light']['scene_xml']).findall('.//light')
    def config(self):
        return (tx['scene_xml'],{k:tx[k] for k in ['floor_style','wall_style']},0,*c['camera'],{})
    bd.SceneRandomizer.get_random_config=config
    arena=bd.LivingRoomTableArena
    if not hasattr(arena,'original'):arena.original=arena.__init__
    def init(self,*a,**kw):
        self.original(*a,**kw)
        for x in self.worldbody.findall('light'): self.worldbody.remove(x)
        for x in lights:self.worldbody.append(x)
    arena.__init__=init
    random.seed(seed); np.random.seed(seed)
    e=ScoredEnvironment(bddl_file_name=str(BDDL),random_init=True,camera_heights=N,camera_widths=N,camera_depths=True,controller=c['controller'],control_freq=20,horizon=1000,hard_reset=False,render_gpu_device_id=6)
    random.seed(seed); e.seed(seed); o=e.reset()
    sim=e.native.env.sim
    c['layout']=sha(sim.data.qpos.copy().tobytes())
    for n in range(60):o,*_=e.step(np.r_[np.zeros(7),-1.])
    stable=[sim.data.get_body_xvelp(k+"_main") for k in e.native.env.objects_dict]
    c["initialization"]=dict(repair="extended gravity settling from 5 to 60 steps",stable=bool(np.max(np.abs(stable))<.04),finite=bool(np.isfinite(sim.data.qpos).all()))
    e.install_contact_monitor(); e.recording=True
    e.native.env.noise=c['noise']
    c['appearance']=sha(sim.model.light_diffuse.tobytes()+sim.model.tex_data.tobytes())
    c['warmup']=60
    return e,c,o
def step(e,c,a):
    state=np.random.get_state()
    np.random.seed(stream(c['seed'],'agentview:'+str(len(e.samples)+1)))
    try:return e.step(a)[0]
    finally:np.random.set_state(state)
def view(e,o,key='agentview'):
    sim=e.native.env.sim
    base=sim.data.get_body_xpos('robot0_link0').copy()
    T=get_camera_extrinsic_matrix(sim,key);T[:3,3]-=base
    return dict(rgb=o[key+'_image'][::-1].copy(),depth=get_real_depth_map(sim,o[key+'_depth'][::-1].squeeze()).copy(),K=get_camera_intrinsic_matrix(sim,key,N,N),T=T,q=o['robot0_joint_pos'].copy(),tcp=o['robot0_eef_pos']-base,quat=o['robot0_eef_quat'].copy(),grip=o['robot0_gripper_qpos'].copy())
