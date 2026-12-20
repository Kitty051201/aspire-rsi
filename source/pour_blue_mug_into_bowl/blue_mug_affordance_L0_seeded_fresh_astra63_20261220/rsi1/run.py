from host import *
import policy,subprocess,traceback,imageio_ffmpeg,time
from PIL import Image,ImageDraw
from libero.libero.envs import env_wrapper as w
class Done(Exception):pass
def save(f,d):
    f.write_text(json.dumps(d,indent=2,default=lambda x:x.tolist()))
def noise(o,c):
    k,l=next(iter(c['noise'].items()))
    state=np.random.get_state()
    np.random.seed(stream(c['seed'],'agentview:0'))
    o['agentview_image']=getattr(w,k if k=='fog' else k+'_blur')(Image.fromarray(o['agentview_image']),l).astype('uint8')
    np.random.set_state(state)
exe=imageio_ffmpeg.get_ffmpeg_exe()
def video(path):
    return subprocess.Popen([exe,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','512x512','-r','20','-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
def episode(i):
    folder=Path(__file__).resolve().parent
    dest=folder/'series'/('B0' if folder.name=='baseline' else 'C1')/'development'/('state_'+str(i))
    assert folder.name!='baseline' or i==0
    dest.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((HOME/'config.json').read_text())[i]
    cfg.update(version=folder.name,code=sha(b''.join(f.read_bytes() for f in sorted(folder.glob('*.py')))),steps=0,category='technical')
    e=None; videos={};events=[];saved=set()
    def log(event,**values):
        events.append(dict(event=event,step=len(e.samples),**values))
        save(dest/'policy_report.json',events)
        if event!='planned_path':print(event,values,flush=True)
    def record(cloud,keep,target,out):
        if '--planning-video' not in sys.argv:return
        if 'planning' not in videos:videos['planning']=video(dest/'planning.mp4')
        im=Image.new('RGB',(512,512),'#122239');dr=ImageDraw.Draw(im)
        def pix(p):return int(256+500*p[1]),int(256+500*(p[0]-.45))
        for p,k in zip(cloud,keep):dr.point(pix(p),fill='gray' if k else 'orange')
        if 'fk' in out:dr.line([pix(p) for p in out['fk']],fill='cyan',width=3)
        u,y=pix(target);dr.ellipse((u-5,y-5,u+5,y+5),outline='yellow',width=2)
        dr.text((8,8),f"Cached map t=0 | step {len(e.samples)} | physical obstacles gray | allowed orange\nTCP exclusion: none | yellow hand target | "+('accepted route' if 'fk' in out else 'candidate failed'),fill='white')
        for _ in range(20):videos['planning'].stdin.write(im.tobytes())
    def observe(tag):
        x=view(e,o)
        if len(e.samples) not in saved:
            np.savez_compressed(dest/f'observation_{len(e.samples):03d}_{tag}.npz',**x)
            saved.add(len(e.samples))
        return x
    def act(a,tag):
        nonlocal o
        if len(e.samples)>=600:raise Done('budget')
        o=step(e,c,a)
        x=view(e,o)
        videos['external'].stdin.write(x['rgb'].tobytes())
        trace.write(json.dumps(dict(step=len(e.samples),phase=tag,action=a.tolist(),**{k:x[k].tolist() for k in ['tcp','quat','grip','q']}))+'\n')
        if len(e.samples)%25==0:print('step',len(e.samples),tag,x['tcp'],x['grip'],flush=True)
        if e.terminal:raise Done('violation' if e.violated else 'official_goal')
        return x
    try:
        e,c,o=create(i);cfg.update(c)
        if not all([c['initialization']['stable'],c['initialization']['finite']]):
            cfg.update(category='invalid_init',reason='unstable');return
        noise(o,c)
        videos['external']=video(dest/'external.mp4')
        videos['external'].stdin.write(o['agentview_image'][::-1].tobytes())
        with (dest/'trace.jsonl').open('w',buffering=1) as trace:
            try:reason=policy.solve(observe,act,log,record)
            except Done as exc:reason=str(exc)
        observe('terminal')
        native_cost=any(any((s['native_cost'] or {}).values()) for s in e.samples)
        cfg.update(category='valid',reason=reason,native=dict(success=e.raw_goal_seen and not native_cost,violation=native_cost),contactfix_v2=dict(success=e.check_success(),violation=e.violated),steps=len(e.samples))
    except Exception as exc:
        traceback.print_exc();cfg.update(category='technical',reason=str(exc))
    finally:
        if e is not None:
            cfg.update(steps=len(e.samples));e.close()
        for name,p in videos.items():
            p.stdin.close()
            if p.wait() or subprocess.call([exe,'-v','error','-xerror','-i',str(dest/(name+'.mp4')),'-f','null','-']):cfg.update(category='technical',reason='video')
        save(dest/'evaluation.json',cfg)
        save(dest/'outcome.json',{k:cfg.get(k) for k in ['category','reason','steps','native','contactfix_v2']})
        print('END',cfg['category'],cfg['steps'],cfg.get('reason'))
episode(int(sys.argv[1]))
