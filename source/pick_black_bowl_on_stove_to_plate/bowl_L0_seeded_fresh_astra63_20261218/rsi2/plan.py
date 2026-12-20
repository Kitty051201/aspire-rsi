from depth import *
from http.server import HTTPServer,BaseHTTPRequestHandler
import io,traceback,json
_original=srv._planner
def seeded(req):
 torch.manual_seed(0);np.random.seed(0);random.seed(0)
 p=_original(req);p.reset_seed();torch.manual_seed(0)
 return p
srv._planner=seeded
def plan(q,xyz,target,quat):
 arm='primary'
 req=srv.PlanRequest(base_frame='base',model='panda',joint_positions={arm:q.tolist()},joint_names={arm:seg.kinematics.joint_names},base_transforms={arm:np.eye(4).tolist()},end_effector_links={arm:'panda_hand'},arm=arm,target=srv.Target(type='pose',position=target.tolist(),quaternion_wxyz=quat.tolist(),frame='base'),scene_points_base64=encode_numpy(xyz.astype('float32')),voxel_size_m=.009,interpolation_dt_s=.04)
 path=decode_numpy(srv._plan(req).joint_positions_base64)
 poses,spheres=fk(path)
 return dict(path=path,poses=poses,spheres=spheres.reshape(len(path),-1,4))
def dispatch(mode,d):
 if mode=='map':
  x,m=cloud(**d)
  return dict(x=x,stats=json.dumps(m),hand=fk(d['q'])[0][0])
 if mode=='plan':return plan(**d)
class Handler(BaseHTTPRequestHandler):
 def do_POST(self):
  try:
   incoming=np.load(io.BytesIO(self.rfile.read(int(self.headers['Content-Length']))),allow_pickle=False)
   out=dispatch(self.path[1:],dict(incoming))
  except Exception as exc:
   traceback.print_exc()
   out={'error':str(getattr(exc,'detail',exc))}
  b=io.BytesIO();np.savez(b,**out); self.send_response(200);self.end_headers();self.wfile.write(b.getvalue())
HTTPServer(('127.0.0.1',12418),Handler).serve_forever()
