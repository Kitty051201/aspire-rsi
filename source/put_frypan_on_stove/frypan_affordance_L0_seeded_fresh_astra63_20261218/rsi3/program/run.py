from host import *
import traceback,subprocess,imageio_ffmpeg
from policy import execute
out=Path(sys.argv[1]);i=int(sys.argv[2]);plan='--planning-video' in sys.argv
class Stop(Exception):pass
def write(n,r):
 p=out/n
 p.write_text(json.dumps(r,indent=2,default=lambda a:a.tolist()))
def video(n,frames):
 f=out/n
 exe=imageio_ffmpeg.get_ffmpeg_exe()
 subprocess.run([exe,'-loglevel','error','-y','-f','rawvideo','-s',f'{N}x{N}','-pix_fmt','rgb24','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(f)],input=b''.join(x.tobytes() for x in frames),check=True)
 subprocess.run([exe,'-v','error','-xerror','-i',str(f),'-f','null','-'],check=True)
def draw(r,t):
 img=np.zeros((N,N,3),np.uint8)
 def pix(a):return ((a[:,:2]*[-325,-325]+[330,190])[:,::-1]).astype('i')
 for k,color in [('cloud',(122,154,170)),('excluded',(245,120,44))]:
    if k in r:
        u,v=pix(r[k]).T;ok=(u>=0)&(v>=0)&(u<N)&(v<N);img[v[ok],u[ok]]=color
 for route in r.get('routes',[]):
    cv2.circle(img,tuple(pix(route['target'][None])[0]),4,(255,200,0),1)
    if 'path' in route:cv2.polylines(img,[pix(route['path'])],False,(68,240,122),2)
 for j,s in enumerate([f"t={t} cached map t=0", "blue: scene / orange: contact carve","yellow: candidate / green: accepted","TCP exclusions: none"]):cv2.putText(img,s,(6,16+15*j),0,.4,(240,240,240),1)
 return img
h=None;frames=[];plots=[];r={};obs={};e=dict(config['cases'][i],task=config['task'],protocol='contactfix-v2',classification='invalid',version=out.parts[0],manifest=json.load(open(D.parent/'manifest.json')),steps=0,control='Panda JOINT_POSITION 20 Hz, delta 0.05 rad, open -1, close +1',limit=600)
e['environment']=json.load(open(D/'context.json'))
e['bddl_sha256']=config['bddl_hash']
e['reproducibility']='See root metadata and repro.json'
trace=(out/'trace.jsonl').open('w')
def capture(tag):
 if str(h.t) in obs:return
 rgb,d,T,K=h.camera(cams[0]);obs[str(h.t)]=tag
 evidence.update({f'{h.t}_rgb':rgb,f'{h.t}_depth':d,f'{h.t}_T':T,f'{h.t}_K':K})
def step(q,g,phase):
 if Path('pause').exists() or time.time()>=1797635165:raise Stop('developer_stopped')
 assert h.t<600
 s=h.state();action=np.r_[np.clip((q-s['q'])/.05,-1,1),g]
 h.raw=h.env.step(action)[0];h.t+=1;e['steps']=h.t
 state=h.state()
 print(json.dumps(dict(phase=phase,action=action,**state),default=lambda x:x.tolist()),file=trace,flush=True)
 if h.t%5==0:(out/'live').write_text(str(h.t))
 frames.append(h.camera(cams[0])[0])
 if plan:plots.append(draw(r,h.t))
 if h.env.terminal:raise Stop('safety_violation' if h.env.violated else 'bilateral_part_contact')
 if h.t>=600:raise Stop('budget')
 return state
evidence={}
try:
 h=Host(i);e['initialization']=h.init
 assert h.init['max_speed']<1.
 capture('initial')
 frames.append(evidence['0_rgb'])
 try:reason=execute(h.state,h.camera,step,capture,r)
 except Stop as x:reason=str(x)
 capture('end')
 e.update(reason=reason,classification='developer_stopped' if reason=='developer_stopped' else 'successful' if h.env.check_success() else 'failed',native_goal=bool(h.env.native.check_success()),native_cost=[x['native_cost'] for x in h.env.samples if x['native_cost']],violation=h.env.violated,safe_success=h.env.check_success())
 assert len(h.env.samples)==h.t
 video('external.mp4',frames)
 if plan:video('plan.mp4',plots or [draw(r,h.t)])
except Exception as exc:
 traceback.print_exc();e.update(classification='invalid',reason=str(exc)[-650:])
finally:
 trace.close()
 if h:h.close()
 for k in ['cloud','excluded','mask']:
    if k in r:evidence[k]=r.pop(k)
 np.savez_compressed(out/'observations.npz',**evidence)
 write('policy_report.json',dict(observations=obs,**r))
 write('outcome.json',{k:e.get(k) for k in ['classification','reason','steps','native_goal','violation','safe_success']})
 write('evaluation.json',e)
 print(e['classification'],e['steps'],e['reason'])

