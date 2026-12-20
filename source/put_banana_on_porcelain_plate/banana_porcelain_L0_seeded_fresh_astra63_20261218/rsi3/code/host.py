import json,random,hashlib,os,sys
from pathlib import Path
import numpy as np
from PIL import Image
import logging
_orig=logging.FileHandler
logging.FileHandler=lambda filename,*a,**k: logging.StreamHandler() if str(filename).endswith("robosuite.log") else _orig(filename,*a,**k)
from libero.libero.envs import env_wrapper as W
from libero.libero.envs.utils import SceneRandomizer
from robosuite.utils.camera_utils import get_camera_intrinsic_matrix,get_camera_extrinsic_matrix,get_real_depth_map
from score import Monitor
logging.FileHandler=_orig
D=Path(__file__).parent
N=384
def digest(*xx):
    return hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in xx)).hexdigest()
def stream(s,name):return int(hashlib.sha256(f'{s}/{name}'.encode()).hexdigest()[:8],16)
def config(i):
    s=2026121801+i
    rand=SceneRandomizer('living_room_table',enable_view_random=True,enable_image_noise=True,noise_severity=[1,10])
    random.seed(stream(s,'appearance'))
    scene,styles=rand.get_random_config()[:2]
    random.seed(stream(s,'camera'))
    views=rand.get_random_config()[3:8]
    return dict(development_case_index=i,seed=s,official_saved_state_id=None,init_mode='seeded',scene=scene,styles=styles,views=views,noise=['motion','gaussian','zoom','fog','glass'][i//2],severity=[1,10][i%2],layout=stream(s,'layout'),light=stream(s,'light'),lighting='ambient/diffuse/specular uniform ±0.1',control='JOINT_POSITION 20Hz',size=N,warmup=10)
def corrupt(c,name,t,rgb):
    if name!='agentview':return rgb
    state=np.random.get_state()
    np.random.seed(stream(c['seed'],f'{name}/{t}'))
    try:
        if c["noise"]=="glass":
            import glass
            return glass.apply(Image.fromarray(rgb),c["severity"]).astype("uint8")
        return getattr(W,c['noise']+('_blur' if c['noise']!='fog' else ''))(Image.fromarray(rgb),c['severity']).astype('uint8')
    finally:np.random.set_state(state)
def make(i):
    c=json.load(open(D/'config.json'))[i]
    assert c['init_mode']=='seeded'
    random.seed(c['layout']);np.random.seed(c['layout'])
    SceneRandomizer.get_random_config=lambda self:(c['scene'],c['styles'],0,*c['views'],{})
    path=os.environ['SAFETY_REPO']+'/libero/libero/bddl_files/human_safety/L0/put_the_banana_on_the_porcelain_plate.bddl'
    e=W.OffScreenRenderEnv(bddl_file_name=path,random_init=True,controller="JOINT_POSITION",camera_depths=True,camera_heights=N,camera_widths=N,render_gpu_device_id=0,hard_reset=False)
    d=e.env
    e.seed(c['layout']);random.seed(c['layout'])
    raw=d.reset()
    sim=d.sim;m=sim.model._model
    rng=np.random.RandomState(c['light'])
    for k in ('ambient','diffuse','specular'):
        x=getattr(m,'light_'+k)
        x[:]=np.clip(x+rng.uniform(-.1,.1,x.shape),0,1)
        c[k]=x.tolist()
    for j in range(c['warmup']):raw=e.step([0.]*7+[-1.])[0]
    c['layout_hash']=digest(sim.data.qpos,sim.data.mocap_pos)
    c['appearance_hash']=digest(m.tex_data,m.light_ambient,m.light_diffuse,m.light_specular)
    c['camera_hash']=digest(sim.data.cam_xpos,sim.data.cam_xmat,m.cam_fovy)
    c['image_hash']=digest(corrupt(c,'agentview',0,raw['agentview_image']))
    c['support']=bool(d._eval_predicate(['on','banana__1_1','left_hand_1']))
    c['repairs']=[]
    controller=d.robots[0].controller
    controller.kp[:]=260.;controller.kd[:]=2*np.sqrt(260.)
    controller.output_max[:]=.14;controller.output_min[:]=-.14;controller.action_scale=None
    c["policy_controller"]=dict(kp=260,damping=1,max_delta=.14)
    mon=Monitor(d)
    return e,raw,c,mon
if __name__=='__main__':
    if sys.argv[1]=='config':
        json.dump([config(i) for i in range(10)],open(D/'config.json','w'),indent=2)
    else:
        for i in map(int,sys.argv[1:]):
            e,r,c,m=make(i)
            print(c,flush=True)
            print(m.pads,m.hand,e.env.robots[0].controller.output_max,r['robot0_eef_pos'],r['robot0_eef_quat'],flush=True)
            with open('proof.tmp','a') as f: print(json.dumps(c),file=f)
            Image.fromarray(corrupt(c,'agentview',0,r['agentview_image'])[::-1]).save(f'pre{i}.png')
            e.close()
def observe(e,r,c,t,name='agentview'):
    sim=e.env.sim
    base=sim.data.get_body_xpos('robot0_link0').copy()
    T=get_camera_extrinsic_matrix(sim,name)
    T[:3,3]-=base
    return dict(rgb=corrupt(c,name,t,r[name+'_image'])[::-1].copy(),depth=get_real_depth_map(sim,r[name+'_depth'].squeeze()[::-1]).copy(),T=T,K=get_camera_intrinsic_matrix(sim,name,N,N),q=r['robot0_joint_pos'].copy(),tcp=r['robot0_eef_pos']-base,width=np.diff(r['robot0_gripper_qpos'][::-1])[0],time=t)
