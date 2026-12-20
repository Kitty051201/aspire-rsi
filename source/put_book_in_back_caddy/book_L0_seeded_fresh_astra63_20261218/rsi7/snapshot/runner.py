from robot import *
import imageio_ffmpeg as ff,subprocess,time,sys,traceback,cv2
from policy import solve,Stop
from datetime import datetime,timezone
def enc(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def dump(path,obj):
    path=Path(path);tmp=path.with_suffix('.new');tmp.write_text(json.dumps(obj,default=enc,indent=2));tmp.replace(path)
def progress(i,k,stage):
    st=json.load(open('status.json'));st.update(seed=2026121801+i,step=k,stage=stage,remaining_seconds=round(1797661789-time.time()),updated=datetime.now(timezone.utc).isoformat())
    dump('status.json',st)
class Video:
    def __init__(self,file):
        self.file=file
        self.p=subprocess.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','320x320','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(file)],stdin=subprocess.PIPE)
    def frame(self,img):self.p.stdin.write(img.tobytes())
    def close(self):
        self.p.stdin.close();assert self.p.wait()==0
        subprocess.run([ff.get_ffmpeg_exe(),'-loglevel','error','-xerror','-i',str(self.file),'-f','null','-'],check=True)
class Interface:
    def __init__(self,e,c,o,out):
        self.e=e;self.c=c;self.o=o;self.out=out;self.k=0;self.i=c['development_case_index']
        self.events=[];self.shots={};self.at='start';self.trace=open(out/'execution_trace.jsonl','w',buffering=1)
        self.video=Video(out/'external.mp4');self.plan=Video(out/'planning.mp4') if '--planning-video' in sys.argv else None
        self.scene=None;self.path=None
        self.frame();self.snap()
    def state(self):return robot(self.e,self.o)
    def observe(self,wrist=False):return camera(self.e,self.c,self.o,self.k,cams[int(wrist)])
    def note(self,event,**kw):
        self.events.append(dict(step=self.k,stage=self.at,event=event,**kw))
        print(self.k,self.at,event,{k:v for k,v in kw.items() if k not in ('joints','waypoints')},flush=True)
        dump(self.out/'policy_report.json',self.events)
    def stage(self,name):
        self.at=name;progress(self.i,self.k,name);self.note('begin')
    def snap(self):
        for cam in [False,True]:
            data=self.observe(cam)
            key=('w' if cam else 'a')+str(self.k)
            for field in ('rgb','depth','T','K'):self.shots[key+'_'+field]=data[field]
    def map(self,pts):self.scene=pts
    def route(self,route,target,accepted):
        self.path=(route,target,accepted)
        if self.plan:self.draw()
    def draw(self):
        img=np.zeros((320,320,3),np.uint8)
        def xy(x):return np.int32(np.array(x)[...,:2]*[260,260]+[18,155])
        if self.scene is not None:
            for x,y in xy(self.scene):
                if 0<=x<320 and 0<=y<320:img[y,x]=[75,110,136]
        label='map t=0 | physical voxels'
        if self.path:
            route,target,ok=self.path
            cv2.polylines(img,[xy(route)],False,(90,245,122) if ok else (255,168,33),2)
            cv2.circle(img,xy(target),5,(255,255,255),1)
            label+=' | '+('accepted' if ok else 'candidate')
        cv2.putText(img,label,(4,15),0,.38,(255,255,255))
        cv2.putText(img,'TCP exclusions: none | step '+str(self.k),(4,312),0,.4,(255,255,255))
        self.plan.frame(img)
    def frame(self):
        self.video.frame(noisy(self.c,self.o,self.k,cams[0]))
        if self.plan:self.draw()
    def step(self,action):
        if self.k>=600:raise Stop('budget')
        self.o,_,done,_=self.e.step(action);self.k+=1
        self.trace.write(json.dumps(dict(step=self.k,stage=self.at,action=action,**self.state()),default=enc)+'\n')
        if self.k%10==0:progress(self.i,self.k,self.at)
        self.frame()
        if done:raise Stop('terminal')
        if self.k==600:raise Stop('budget')
    def close(self):
        self.snap();self.video.close()
        if self.plan:self.plan.close()
        self.trace.close();np.savez_compressed(self.out/'observations.npz',**self.shots)
        dump(self.out/'policy_report.json',self.events)
if __name__=='__main__':
    i=int(sys.argv[1]);out=Path(sys.argv[2]);assert 0<=i<10
    progress(i,0,'initialization')
    e,c,o,f=create(i)
    try:
        if not all(v for _,v in f['predicates']) or any(r['violated'] for r in f['safety']) or e.native.check_success():raise ValueError('invalid initialization')
        io=Interface(e,c,o,out)
        e.install_contact_monitor();e.recording=True
        try:solve(io)
        except Stop as exc:reason=str(exc)
        finally:io.close()
        assert len(e.samples)==io.k
        result=dict(success=e.raw_goal_seen and not e.violated,violation=e.violated,steps=io.k,reason=reason,stage=io.at)
        dump(out/'outcome.json',result)
        dump(out/'evaluation.json',dict(**c,**result,initialization=f,repairs=[],raw_goal=e.raw_goal_seen,native_cost=[x['native_cost'] for x in e.samples],first_violation=e.first_violation,version=json.load(open('status.json'))['version'],manifest=json.load(open(Path(__file__).parent/'manifest.json'))))
        print(result)
    finally:e.close()
