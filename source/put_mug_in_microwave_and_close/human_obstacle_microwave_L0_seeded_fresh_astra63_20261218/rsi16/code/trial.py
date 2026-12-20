import sys,os,time,json,subprocess,hashlib,traceback,argparse,shutil
from pathlib import Path
import numpy as np
from PIL import Image
from sense import export
from client import Worker
import host,policy,imageio_ffmpeg
def convert(x):
 if isinstance(x,np.ndarray):return x.tolist()
 return x.item()
def write(k,x): (out/k).write_text(json.dumps(x,default=convert,indent=2))
def event(label,**data):
 if 'scene' in data:
  scene=data.pop('scene')
  if args.planning_video:
   from PIL import ImageDraw
   a=np.zeros((640,800,3),dtype='uint8')
   def px(p):return np.round([400+p[1]*625,595-p[0]*510-p[2]*195]).astype(int)
   uv=np.asarray([px(p) for p in scene])
   ok=(uv[:,0]>=0)&(uv[:,0]<800)&(uv[:,1]>=80)&(uv[:,1]<640)
   a[uv[ok,1],uv[ok,0]]=[85,141,178]
   im=Image.fromarray(a);draw=ImageDraw.Draw(im)
   draw.text((10,10),f"Step {n}  |  mapped obstacles cached t=0 s  |  {data['name']}  |  physical points blue",fill='white')
   draw.text((10,32),"Orange candidate TCP target / green accepted TCP target / no separate TCP exclusion",fill='white')
   x,y=px(data['target']);draw.ellipse((x-5,y-5,x+5,y+5),fill='orange' if data['route'] is None else 'lime')
   if data['route'] is not None:
    draw.text((10,55),"Accepted joint route (inset)",fill='white')
    for i,q in enumerate(data['route'].T):
     if len(q)>1:draw.line([(10+150*j/(len(q)-1),145-20*x) for j,x in enumerate(q)],fill=(80+20*i,210,100))
   planframes.append(im.tobytes())
 data=dict(step=n,event=label,**data)
 events.append(data)
 print('event',n,label,{k:v for k,v in data.items() if k not in ('route','boxes','rotation')})
def save(name,o):
 if n in frames:return
 frames[n]=name
 Image.fromarray(o['agentview']['rgb']).save(out/f'observation_{n:03}_{name}.jpg',quality=94)
def step(a,stage):
 global n,obs
 raw,_,done,info=e.step(a)
 n+=1
 obs=export(e,host.noise(raw,cfg,n))
 trace.write(json.dumps(dict(n=n,stage=stage,action=a,tcp=obs['tcp'],q=obs['j'],width=obs['gap']),default=convert)+'\n')
 video.stdin.write(obs['agentview']['rgb'].tobytes())
 if done or n>=600:raise policy.Stop('terminal' if done else 'budget')
 return obs
def run(i):
 global e,obs,cfg,n,frames,events,out,video,trace
 n=0;frames={};events=[]
 out=Path(args.dest)/f'state_{i}';out.mkdir(parents=True,exist_ok=True)
 e,raw,cfg=host.start(i)
 obs=export(e,raw)
 d=e.native.env
 ctrl=d.robots[0].controller
 ctrl.output_max[:]=.085;ctrl.output_min[:]=-.085;ctrl.action_scale=None
 ctrl.kp[:]=300.;ctrl.kd[:]=2*np.sqrt(300.)
 initial=host.evaluate_all_constraints(d)
 cfg.update(layout=host.digest(d.sim.data.qpos,d.sim.data.body_xpos),camera=host.digest(d.sim.data.cam_xpos,d.sim.data.cam_xmat,d.sim.model.cam_fovy),appearance=host.digest(d.sim.model.light_pos,d.sim.model.light_diffuse,d.sim.model.tex_data),noisy=host.digest(raw['agentview_image']),warmup_steps=5,initial=initial,repairs=[],controller='JOINT_POSITION kp=300 critical 20Hz max_delta=.085',scoring='contactfix-v2')
 body=d.obj_body_id['white_yellow_mug_1']
 j=d.sim.model.jnt_dofadr[d.sim.model.body_jntadr[body]]
 cfg.update(mug_speed=float(np.linalg.norm(d.sim.data.qvel[j:j+3])),official_revision='19ec8df23eedfbb9265bafd3e56495fcebfcfcd0')
 if cfg['mug_speed']>.2 or any(row['violated'] for row in initial) or e.check_success() or not np.isfinite(d.sim.data.qpos).all():
  write('evaluation.json',dict(**cfg,status='invalid_initialization'));e.close();return
 ff=imageio_ffmpeg.get_ffmpeg_exe()
 video=subprocess.Popen([ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','320x320','-r','20','-i','-','-vcodec','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'external.mp4')],stdin=subprocess.PIPE)
 video.stdin.write(obs['agentview']['rgb'].tobytes())
 trace=open(out/'trace.jsonl','w',buffering=1)
 w=Worker();technical=False
 try:
  policy.Policy(obs,step,w,event,save).run()
  reason='sequence_complete'
 except policy.Stop as exc:reason=str(exc)
 except Exception as exc:traceback.print_exc();technical=True;reason=str(exc)
 finally:
  video.stdin.close();video.wait();trace.close();w.close()
 save('end',obs)
 if planframes:
  subprocess.run([ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','800x640','-r','1','-i','-','-vcodec','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'planning.mp4')],input=b''.join(planframes),check=True)
 subprocess.run([ff,'-loglevel','error','-xerror','-i',str(out/'external.mp4'),'-f','null','-'],check=True)
 native=any(any(row['native_violated'] for row in s['constraints']) for s in e.samples)
 outcome=dict(steps=n,termination=reason,status='technical' if technical else 'success' if e.check_success() else 'policy_failure',native_violation=native,native_safe_success=e.raw_goal_seen and not native,raw_goal=e.raw_goal_seen,corrected_violation=e.violated,corrected_safe_success=e.check_success(),first_violation=e.first_violation)
 write('outcome.json',outcome);write('evaluation.json',dict(**cfg,**outcome))
 write('policy_report.json',dict(events=events,frames=frames))
 print('outcome',outcome)
 e.close()
parser=argparse.ArgumentParser()
parser.add_argument('index',type=int);parser.add_argument('dest');parser.add_argument('--planning-video',action='store_true')
args=parser.parse_args()
planframes=[]
run(args.index)
