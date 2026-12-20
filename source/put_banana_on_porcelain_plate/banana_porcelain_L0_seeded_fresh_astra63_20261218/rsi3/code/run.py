from host import *
from policy import run
import traceback,subprocess,imageio_ffmpeg,datetime,cv2
class Done(Exception):pass
def save(path,x):
    tmp=path.with_suffix('.new')
    tmp.write_text(json.dumps(x,default=lambda v:v.tolist(),indent=2))
    tmp.replace(path)
def video(path):
    v=imageio_ffmpeg.write_frames(str(path),(N,N),fps=20,codec='libx264',pix_fmt_out='yuv420p',output_params=['-movflags','+faststart'],ffmpeg_log_level='error')
    v.send(None)
    return v
def draw(x):
    a=np.zeros((N,N,3),np.uint8)
    def proj(p):return np.int32(np.c_[192+p[:,1]*330,315-230*p[:,2]-150*p[:,0]])
    if x:
        y=proj(x['cloud'])
        y=y[((y>=0)&(y<N)).all(1)]
        a[y[:,1],y[:,0]]=[55,120,170]
        cv2.polylines(a,[proj(x['path'])],False,(70,245,145),2)
        cv2.circle(a,tuple(proj(x['goal'][None])[0]),5,(255,190,0),2)
        for j,s in enumerate(['cached depth t=0 / physical map',f"accepted {x['tag']} step {x['time']}",'target orange / no TCP exclusions']):
            cv2.putText(a,s,(6,17+18*j),0,.44,(235,235,235))
    return a
def main(i):
    status=json.load(open('status.json'))
    if status.get('version')!=D.parent.name:status.update(completed=[],successful=[],failed=[],invalid=[],untested=list(range(10)),consumed={})
    status.update(status='running',version=D.parent.name,current=i,steps=0,phase='initializing')
    save(Path('status.json'),status)
    c=json.load(open(D/'config.json'))[i]
    goal=False; t=0; e=None; mon=None
    out=Path.cwd()/sys.argv[2]
    events=[]; evidence={};last=None;active=None
    stream=video(out/'external.mp4')
    planning=video(out/'planning.mp4') if '--planning-video' in sys.argv else None
    trace=open(out/'trace.jsonl','w',buffering=1)
    reason='initialization_error'
    try:
        e,raw,c,mon=make(i)
        if not c["support"]:raise ValueError('unstable initial support')
        reason='technical_error'
        def obs(name='agentview'):return observe(e,raw,c,t,name)
        def snap(o):
            if f'rgb{t}' not in evidence:
                evidence.update({k+str(t):o[k] for k in ['rgb','depth','T','K','q']})
        def log(k,x):
            nonlocal active
            if k=='route':
                active=x
                events.append({a:b for a,b in x.items() if a!='cloud'})
            else:events.append({a:len(b) for a,b in x.items()})
        def record(o):
            stream.send(o['rgb'])
            if planning:planning.send(draw(active))
        def act(a,tag):
            nonlocal t,raw,goal,last
            if datetime.datetime.now(datetime.timezone.utc).timestamp()>datetime.datetime.fromisoformat(status['deadline_utc']).timestamp()-5:raise Done('developer_stopped')
            mon.begin()
            raw,_,goal,info=e.step(a)
            t+=1
            mon.sample(True)
            o=obs()
            record(o)
            print(json.dumps(dict(t=t,tag=tag,action=a,q=o['q'],tcp=o['tcp'],width=o['width']),default=lambda z:z.tolist()),file=trace)
            if tag!=last or t%50==0:
                snap(o);last=tag;status.update(steps=t,phase=tag);save(Path('status.json'),status)
            if mon.first or goal or t>=600:raise Done('safety_violation' if mon.first else 'success' if goal else 'budget')
            return {k:o[k] for k in ('q','tcp','width','time')}
        snap(obs());record(obs())
        reason=run(obs,act,log)
    except Done as d:reason=str(d)
    except Exception:traceback.print_exc()
    finally:
        if e:
            snap(obs());e.close()
        trace.close()
        stream.close()
        if planning:planning.close()
        np.savez_compressed(out/'observations.npz',**evidence)
        save(out/'policy_report.json',events)
        score=mon.report(bool(goal)) if mon else {}
        ev=dict(**c,**score,steps=t,reason=reason,version_folder=D.parent.name,protocol=json.load(open(D/'manifest.json')))
        if evidence:
            rc=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(out/'external.mp4'),'-f','null','-']).returncode
            ev['decoded']=rc==0
            if rc:ev['reason']='technical_error'
        save(out/'evaluation.json',ev)
        save(out/'outcome.json',dict(steps=t,reason=reason,**score))
        print('outcome',reason,t,score)
        status.update(status='review',steps=t,last_reason=reason)
        save(Path('status.json'),status)
if __name__=='__main__':main(int(sys.argv[1]))
