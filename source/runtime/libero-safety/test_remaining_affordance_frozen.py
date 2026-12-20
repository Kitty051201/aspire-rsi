"""External transport for immutable fork RSI3 and blue-mug RSI20."""
import argparse,copy,hashlib,json,os,runpy,sys,traceback
from pathlib import Path
import test_affordance_frozen as common
B=common.B;RT=common.RT;SELF=Path(__file__).resolve()
common.S={'fork':('fork_affordance_L0_seeded_fresh_astra63_20261218','rsi3','snapshot',12600),'blue':('blue_mug_affordance_L0_seeded_fresh_astra63_20261218','rsi20','snapshot',12800)}
common.SELF=SELF
paths=common.paths;save=common.save;status=common.status;verify=common.verify
def service(k,name):
 _,code,_,_,_,base=paths(k);sys.path.insert(0,str(code));import http.server
 original=http.server.HTTPServer
 class Server(original):
  def __init__(self,address,*a,**kw):super().__init__((address[0],base+{'dino':12,'sam':14,'plan':18}[name]),*a,**kw)
 http.server.HTTPServer=Server
 if name=='sam':
  if k=='fork':
   import random,numpy as np,torch
   random.seed(0);np.random.seed(0);torch.manual_seed(0)
  from cap_harness.providers.sam3.service import main
  sys.argv=['sam3','--port',str(base+14),'--checkpoint',str(B/'models/sam3/sam3.pt')];main()
 else:
  file=code/('dino.py' if name=='dino' else 'cu.py' if k=='fork' else 'arm.py');sys.argv=[str(file)];runpy.run_path(str(file),run_name='__main__')
def wrap_native(domain,control_class):
 # Reuse the exact existing scorer around the frozen ControlEnv-created domain.
 # This preserves Blue's native OSC controller and never creates a second sim.
 from safety_bridge import ScoredEnvironment
 import libero.libero.envs as envs
 native=control_class.__new__(control_class);native.env=domain;old=envs.OffScreenRenderEnv
 envs.OffScreenRenderEnv=lambda **kw:native
 try:return ScoredEnvironment()
 finally:envs.OffScreenRenderEnv=old
def worker(k,i,folder):
 import numpy as np,random,xml.etree.ElementTree as ET
 task,code,out,gpu,_,base=paths(k);manifest=verify(k);row=next(r for r in manifest['cases'] if r['test_case_id']==i);root=code.parent.parent;os.chdir(folder);sys.path.insert(0,str(code));Path('assignment.json').write_bytes((root/'assignment.json').read_bytes())
 import host,policy
 e=None;domain=None;t=0;phase='initializing';last={};result=dict(task=task,version=common.S[k][1],test_case_id=i,seed=row['seed'],official_saved_state_id=None,status='invalid',steps=0,safe_success=False,violation=False,additional_obstacle_contact=False,extra_object_count=0,configuration_manifest=str(out/'manifest.json'),configuration_bddl_sha256=row['bddl_sha256'],configuration_scene_sha256=row['scene_sha256'],policy_sha256=hashlib.sha256((code/'policy.py').read_bytes()).hexdigest(),harness_sha256=hashlib.sha256(SELF.read_bytes()).hexdigest(),harness_dependency_sha256=hashlib.sha256((RT/'test_affordance_frozen.py').read_bytes()).hexdigest(),effective_layout_seed=row['seed'])
 class End(Exception):pass
 def log(*args,**kw):
  nonlocal last
  if k=='blue' and args and isinstance(args[0],dict):kw=args[0]
  last={a:b for a,b in kw.items() if a in ['goal','target','arrival','reason','phase','rejected','grasp','handle']}
 try:
  status(k,i,0,'initializing')
  if k=='fork':
   from score import fixed_goal,dual
   original=host.ScoredEnvironment
   class Scored(original):
    def __init__(self,**kw):kw.update(bddl_file_name=row['bddl'],render_gpu_device_id=gpu);super().__init__(**kw)
   host.ScoredEnvironment=Scored
   lamps=[dict(l.attrib) for l in ET.parse(row['scene_xml']).findall('./worldbody/light')]
   for l in lamps:
    for a,v in {'dir':'0 0 -1','pos':'0 0 0','diffuse':'.7 .7 .7','specular':'.3 .3 .3','castshadow':'true','directional':'false'}.items():l.setdefault(a,v)
   cfg=dict(seed=row['seed'],texture={'scene_xml':row['scene_xml'],**row['scene_properties']},lamps=lamps,camera=row['views'],noise=row['noise']['official_type'],severity=row['noise']['severity'])
   if cfg['noise']=='glass':host.fast=lambda image,severity:np.asarray(host.w.glass_blur(host.Image.fromarray(image),severity),np.uint8)
   e,o,init=host.reset(cfg);result.update(initialization='validated',initialization_report=init)
   import perception
   originalpost=perception.requests.post
   def post(url,*a,**kw):
    for p,q in [(12612,base+12),(12614,base+14),(12618,base+18)]:url=url.replace(':'+str(p),':'+str(q))
    return originalpost(url,*a,**kw)
   perception.requests.post=post
   def step(action,tag):
    nonlocal t,o,phase
    phase=tag
    if t>=600:raise End('budget')
    o,_,_,_=e.step(action);t+=1;a=host.observe(e,o,cfg,t)
    if t%20==0:status(k,i,t,tag)
    if e.violated or fixed_goal(e):raise End('violation' if e.violated else 'goal')
    if t==600:raise End('budget')
    return a
   a=host.observe(e,o,cfg,0);random.seed(0);np.random.seed(0)
   try:reason=policy.run(a,step,log)
   except End as ex:reason=str(ex)
   scored=dual(e);result.update(scored);safe=bool(scored['corrected_safe_success'])
  else:
   from safety_bridge import evaluate_all_constraints
   original_control=host.W.ControlEnv
   class Control(original_control):
    def __init__(self,*a,**kw):kw['render_gpu_device_id']=gpu;super().__init__(*a,**kw)
   host.W.ControlEnv=Control;host.file=row['bddl'];cfg=copy.deepcopy(json.loads((code/'cases.json').read_text())[0]);cfg.update(seed=row['seed'],layout=row['seed'],lights=host.stream(row['seed'],'lights'),scene=[row['scene_xml'],row['scene_properties']],view=row['views'],noise=[row['noise']['official_type'],row['noise']['severity']]);Path('cases.json').write_text(json.dumps([cfg]))
   if cfg['noise'][0]=='glass':
    import fastglass
    fastglass.fast=lambda image,severity:np.asarray(host.W.glass_blur(image,severity),np.uint8)
   domain,cfg,o=host.start(0)
   finite=bool(np.isfinite(domain.sim.data.qpos).all());stable=bool(np.max(abs(domain.sim.data.qvel[9:]))<5)
   if not finite or not stable or domain._check_success() or any(x['violated'] for x in evaluate_all_constraints(domain)):raise ValueError('Invalid blue mug initialization')
   e=wrap_native(domain,original_control);e.install_contact_monitor();e.recording=True
   result.update(initialization='validated',initialization_report={'warmup':30,'finite':finite,'stable':stable},controller_kp=domain.robots[0].controller.kp.tolist(),controller_output_max=domain.robots[0].controller.output_max.tolist())
   originalopen=policy.U.urlopen
   def urlopen(url,*a,**kw):
    if hasattr(url,'full_url'):
     url.full_url=url.full_url.replace(':12412',':'+str(base+12)).replace(':12414',':'+str(base+14)).replace(':12418',':'+str(base+18))
    else:url=url.replace(':12412',':'+str(base+12)).replace(':12414',':'+str(base+14)).replace(':12418',':'+str(base+18))
    return originalopen(url,*a,**kw)
   policy.U.urlopen=urlopen
   def state():return o['robot0_joint_pos'].copy(),o['robot0_eef_pos']-domain.robots[0].base_pos,domain.robots[0].controller.ee_ori_mat@np.array([[0,-1,0],[1,0,0],[0,0,1]])
   def observe():
    pair=[]
    for name in ['agentview','robot0_eye_in_hand']:
     T=host.cam.get_camera_extrinsic_matrix(domain.sim,name);T[:3,3]-=domain.robots[0].base_pos;K=host.cam.get_camera_intrinsic_matrix(domain.sim,name,host.N,host.N);d=host.cam.get_real_depth_map(domain.sim,o[name+'_depth'][::-1].squeeze());pair.append(dict(rgb=host.image(cfg,o,name,t),d=d,K=K,T=T,q=state()[0]))
    return pair
   def move(action,tag):
    nonlocal t,o,phase
    phase=tag
    if t>=600:raise End('budget')
    o,_,done,_=e.step(action);t+=1
    if t%20==0:status(k,i,t,tag)
    if done:raise End('violation' if e.violated else 'goal')
    if t==600:raise End('budget')
   random.seed(8);np.random.seed(8)
   try:reason=policy.policy(observe,move,state,log,lambda *a:None)
   except End as ex:reason=str(ex)
   bad=any(any(c['native_violated'] for c in sample['constraints']) for sample in e.samples);safe=e.check_success();result.update(native_goal=e.raw_goal_seen,native_violation=bad,native_safe_success=e.raw_goal_seen and not bad)
  result.update(status='success' if safe else 'failed',reason=reason,safe_success=safe,extended_safe_success=safe,violation=e.violated,first_violation=e.first_violation)
 except Exception as ex:result.update(reason=str(ex),technical_exception=type(ex).__name__);traceback.print_exc()
 finally:
  result.update(steps=t,failure_stage=phase if result['status']!='success' else None,failure_context=last if result['status']!='success' else {})
  if e:e.close()
  elif domain:domain.close()
  save(out/f'state_{i}/evaluation.json',result);status(k)
common.service=service;common.worker=worker
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--kind',choices=list(common.S),required=True);p.add_argument('--service');p.add_argument('--worker',type=int);p.add_argument('--folder');p.add_argument('--launch',action='store_true');a=p.parse_args()
 if a.service:service(a.kind,a.service)
 elif a.worker is not None:worker(a.kind,a.worker,a.folder)
 elif a.launch:common.launch(a.kind)
