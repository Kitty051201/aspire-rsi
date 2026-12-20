from host import *
import subprocess,imageio_ffmpeg,traceback,time
from policy import solve
import argparse
class End(Exception):pass
def save(p,x):
 Path(p).write_text(json.dumps(x,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v),indent=1))
class Video:
 def __init__(self,p):
  self.path=p
  self.ff=imageio_ffmpeg.get_ffmpeg_exe()
  self.proc=subprocess.Popen([self.ff,'-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',str(H)+'x'+str(H),'-r','20','-i','-','-an','-vcodec','libx264','-pix_fmt','yuv420p','-movflags','+faststart','-y',p],stdin=subprocess.PIPE)
 def put(self,a):self.proc.stdin.write(a.tobytes())
 def close(self):
  self.proc.stdin.close()
  assert self.proc.wait()==0
  subprocess.run([self.ff,'-v','error','-xerror','-i',self.path,'-f','null','-'],check=True)
def run(c,planning):
 e,o=build(c)
 s=e.sim
 cfg=dict(**c,initialization_steps=15,repair='same-name textures resolved at official assets/textures',initial=fingerprint(c,e,o),scoring='contactfix-v2',protocol=json.load(open('protocol.json')))
 assert not any(r['violated'] for r in evaluate_all_constraints(e.native.env))
 for name,obj in e.native.env.objects_dict.items():
  if name not in e.native.env.dyn_objects_names:
   assert np.linalg.norm(s.data.get_joint_qvel(obj.joints[0])[:3])<.08,name
 e.recording=True
 vid=Video('external.mp4')
 pv=Video('planning.mp4') if planning else None
 trace=open('trace.jsonl','w')
 reports=[];seen=set()
 def report(*a):
  reports.append([len(e.samples),*a]);print(len(e.samples),*a,flush=True)
 def state():
  return dict(q=o['robot0_joint_pos'].copy(),tcp=o['robot0_eef_pos']-e.native.env.robots[0].base_pos,quat=o['robot0_eef_quat'].copy(),finger=o['robot0_gripper_qpos'].copy())
 def look(j=0):
  x=observe(e,o,c,len(e.samples),j)
  h=digest(x['rgb'])
  if h not in seen:
   np.savez_compressed(f"observation_{len(e.samples):03}_{j}.npz",**x)
   seen.add(h)
  return x
 def step(a,stage):
  nonlocal o
  if time.time()>1797737233:raise End('developer_stopped')
  o=e.step(np.asarray(a))[0]
  vid.put(noisy(c,o,len(e.samples)))
  st=state()
  print(json.dumps(dict(stage=stage,t=len(e.samples),action=list(a),**st),default=lambda v:v.tolist()),file=trace,flush=True)
  if e.terminal:raise End('unsafe' if e.violated else 'goal')
  if len(e.samples)>=600:raise End('budget')
  return st
 vid.put(noisy(c,o,0))
 ctrl=e.native.env.robots[0].controller
 scale=ctrl.output_max/ctrl.input_max
 report('scale',scale)
 random.seed(0);np.random.seed(0)
 try:reason=solve(look,step,report,scale,pv)
 except End as exc:reason=str(exc)
 except Exception:
  traceback.print_exc();reason='technical'
 look()
 vid.close()
 if pv:pv.close()
 trace.close()
 result=dict(steps=len(e.samples),termination=reason,success=e.raw_goal_seen and not e.violated,violation=e.violated,native_violation=any(r['native_violated'] for a in e.samples for r in a['constraints']),raw_goal=e.raw_goal_seen,first_violation=e.first_violation,native_cost_steps=[a['control_step'] for a in e.samples if any(a['native_cost'].values())])
 save('outcome.json',result);save('policy_report.json',reports);save('evaluation.json',dict(**cfg,**result))
 print(result)
 e.close()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('index',type=int);a.add_argument('--planning-video',action='store_true');a=a.parse_args()
 run(json.load(open('cases.json'))[a.index],a.planning_video)
