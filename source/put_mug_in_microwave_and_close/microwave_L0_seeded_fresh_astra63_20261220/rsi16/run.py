from host import *
from snapshot import observe
import sys,time,subprocess,traceback,imageio_ffmpeg,cv2
from policy import Policy,Stop
def dump(path,data):
 Path(path).write_text(json.dumps(data,indent=2,default=lambda x:x.tolist()))
class End(Exception):pass
class Host:
 def __init__(self,c,out):
  self.c=c; self.out=out;self.t=0;self.e=None;self.o=None;self.video=None;self.native=False;self.reason='technical';self.events=[];self.obs={}
 def selfstate(self):
  m=self.e.native.env.sim;o=self.o
  return (o['robot0_joint_pos'].copy(),o['robot0_eef_pos']-m.data.get_body_xpos('robot0_link0'),o['robot0_eef_quat'].copy(),o['robot0_gripper_qpos'].copy())
 def see(self):
  a=observe(self.e,self.o,self.c,self.t)[0]
  if self.t not in self.obs:
   np.savez_compressed(self.out/f'observation_{self.t}.npz',**{f'{i}_{k}':v for i,b in enumerate(a) for k,v in zip(['rgb','depth','K','X'],b)})
   self.obs[self.t]=True
  return a
 def step(self,action,phase):
  if time.time()>__import__('datetime').datetime.fromisoformat('2026-12-20T15:16:54+08:00').timestamp():self.reason='developer_stopped';raise End
  self.o,_,done,info=self.e.step(action)
  self.t+=1;self.frame()
  self.native|=any(info.get('cost',{}).values())
  q,p,r,g=self.selfstate()
  self.trace.write(json.dumps([self.t,phase,action.tolist(),q.tolist(),p.tolist(),r.tolist(),g.tolist(),info.get('cost')])+'\n')
  if done or self.t>=600:
   self.reason='safety_violation' if self.e.violated else 'safe_success' if self.e.raw_goal_seen else 'budget'
   raise End
  return q,p,r,g
 def frame(self):
  self.video.send(np.ascontiguousarray(self.o['agentview_image'][::-1]))
 def log(self,*data):
  print(self.t,*data,flush=True);self.events.append([self.t,*data])
 def run(self):
  E=dict(self.c,initialization={'warmup':10,'repairs':[]},scoring='contactfix-v2')
  self.trace=open(self.out/'trace.jsonl','w',buffering=1)
  try:
   self.e,self.o=start(self.c);e=self.e;d=e.native.env;m=d.sim
   names=[{m.model.geom_name2id(g) for g in d.get_object(n).contact_geoms} for n in ['bottle_of_dish_soap_1','white_place_box_1','white_yellow_mug_1']]
   pairs=[{int(c.geom1),int(c.geom2)} for c in m.data.contact[:m.data.ncon]]
   support=any(b&names[0] and b&names[1] for b in pairs) and any(b&names[2] and any('table' in (m.model.geom_id2name(k) or '') for k in b) for b in pairs)
   E['initialization'].update(layout=digest(m.data.qpos,m.model.body_pos),appearance=digest(m.model.light_diffuse,m.model.tex_data),camera=digest(m.model.cam_pos,m.model.cam_quat),support=bool(support),max_speed=float(abs(m.data.qvel).max()))
   if not support or abs(m.data.qvel).max()>.2 or any(r['violated'] for r in evaluate_all_constraints(d)) or not d._eval_predicate(['open','microwave_1']):
    self.reason='invalid_initialization';raise End
   e.install_contact_monitor();e.recording=True
   self.video=imageio_ffmpeg.write_frames(str(self.out/'external.mp4'),(N,N),fps=20,codec='libx264',pix_fmt_out='yuv420p',output_params=['-movflags','+faststart'])
   self.video.send(None);self.frame()
   scale=np.array(d.robots[0].controller.output_max)
   self.log('scale',scale)
   np.random.seed(17);random.seed(17)
   Policy(self.see,self.step,self.selfstate,self.log,scale,self.out if '--planning-video' in sys.argv else None).run()
   self.reason='task_incomplete'
  except End:pass
  except Stop as ex:self.reason=str(ex)
  except Exception:traceback.print_exc()
  finally:
   if self.video:
    self.see();self.video.close()
    v=cv2.VideoCapture(str(self.out/'external.mp4'));n=0
    while v.read()[0]:n+=1
    v.release();E['decoded_frames']=n
   self.trace.close()
   if self.e:
    E.update(raw_goal=self.e.raw_goal_seen,contactfix_violation=self.e.violated,native_violation=self.native,native_success=self.e.raw_goal_seen and not self.native,first_violation=self.e.first_violation)
    self.e.close()
   E.update(steps=self.t,termination=self.reason,safe_success=self.reason=='safe_success')
   dump(self.out/'policy_report.json',self.events);dump(self.out/'evaluation.json',E)
   dump(self.out/'outcome.json',{k:E[k] for k in ['steps','termination','safe_success']});print(self.t,self.reason)
if __name__=='__main__':
 p=Path(__file__).resolve().parent;i=int(sys.argv[1]);assert 0<=i<10 and (p.name!='baseline' or i==0)
 out=p/'series'/('B0' if p.name=='baseline' else 'C1')/'development'/f'state_{i}'
 Host(json.load(open(p/'config.json'))[i],out).run()
