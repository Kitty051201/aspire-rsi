from prepare import *
import time,sys,cv2,torch
from PIL import Image
from safety_bridge import ScoredEnvironment
from cap_harness.libero.adapter import LiberoAdapter as A,_default_depth_converter
from libero.libero.envs import env_wrapper as W
from scipy.spatial.transform import Rotation as R
D=Path(__file__).resolve().parent
config=json.load(open(D/'config.json'))
def sha(*a):return hashlib.sha256(b''.join(np.asarray(i).tobytes() for i in a)).hexdigest()
cams=['agentview','robot0_eye_in_hand']
N=384
class Host:
 def __init__(self,i):
    self.c=c=config['cases'][i]
    s=c['seed']
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    assert c['init_mode']=='seeded'
    SceneRandomizer.get_random_config=lambda _:tuple(c['scene'][:-1]+[{}])
    self.env=e=ScoredEnvironment(bddl_file_name=config['bddl'],camera_names=cams,camera_depths=True,camera_heights=N,camera_widths=N,controller='JOINT_POSITION',control_freq=20,horizon=605,random_init=True,render_gpu_device_id=6)
    e.seed(s);random.seed(s)
    self.raw=e.reset()
    sim=self.sim=e.sim
    self.t=0
    for k in range(5):self.raw=e.step(np.r_[np.zeros(7),-1])[0]
    assert np.isfinite(sim.data.qpos).all() and not e.native.check_success()
    domain=e.native.env
    print('domain',domain.scene_xml,domain.scene_properties,domain.vertical_view,domain.horizon_view,domain.parsed_problem['constraints'])
    assert domain.scene_xml==c['scene'][0] and not domain.parsed_problem['constraints']
    e.install_contact_monitor();e.recording=True
    self.B=np.linalg.inv(A._body_transform(sim,'robot0_base'))
    self.init=dict(layout=sha(sim.data.qpos,sim.model.body_pos),appearance=sha(sim.model.light_pos,sim.model.light_diffuse,sim.model.tex_data),warmup=5,repairs=[],max_speed=float(abs(sim.data.qvel).max()))
    print('controller',domain.robots[0].controller.output_max,domain.robots[0].controller.input_max)
 def camera(self,n):
    x=self.raw[n+'_image']
    key,k=self.c['scene'][-1]
    old=np.random.get_state()
    try:
        np.random.seed(seed(self.c['seed'],n+'/'+str(self.t)))
        rgb=np.asarray(getattr(W,{'motion':'motion_blur','zoom':'zoom_blur','glass':'glass_blur','gaussian':'gaussian_blur','fog':'fog'}[key])(Image.fromarray(x),k),dtype=np.uint8)[::-1].copy()
    finally:np.random.set_state(old)
    dep=_default_depth_converter(self.sim,self.raw[n+'_depth'].squeeze()[::-1]).astype('f')
    T=self.B@A._camera_transform(self.sim,n)@np.diag([1,-1,-1,1])
    f=N/2/np.tan(np.deg2rad(A._camera_fovy(self.sim,n)/2))
    return rgb,dep,T,np.array([[f,0,(N-1)/2],[0,f,(N-1)/2],[0,0,1]])
 def state(self):
    p=self.raw
    return dict(q=p['robot0_joint_pos'].copy(),grip=p['robot0_gripper_qpos'].copy(),tcp=self.B[:3,:3]@p['robot0_eef_pos']+self.B[:3,3],rot=self.B[:3,:3]@R.from_quat(p['robot0_eef_quat']).as_matrix(),t=self.t)
 def close(self):self.env.close()
if __name__=='__main__':
 runs=[]
 for i in (0,0,1):
    h=Host(i)
    a=h.init
    for n in cams:
        rgb,d,T,K=h.camera(n)
        a[n]=[sha(T,K),sha(rgb,d)]
        np.savez(f"diag{len(runs)}{n}.npz",rgb=rgb,d=d,raw=h.raw[n+"_image"])
        assert sha(rgb)==sha(h.camera(n)[0])
        if i==0 and not runs and n==cams[0]:
            np.savez('sample.npz',rgb=rgb,depth=d,T=T,K=K,**h.state());Image.fromarray(rgb).save('sample.png')
    print(h.state(),a,flush=True)
    runs.append(a);h.close()
 json.dump(runs,open('repro.json','w'),indent=2)
 assert all(runs[0][k]==runs[1][k] for k in ("layout","appearance","robot0_eye_in_hand")) and all(runs[0][k]!=runs[2][k] for k in ['layout','appearance','agentview'])
 print('verified')

