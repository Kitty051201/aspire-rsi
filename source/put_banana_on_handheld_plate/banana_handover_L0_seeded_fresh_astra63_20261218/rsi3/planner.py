from depth import *
from cap_harness.providers.curobo import service as sv
from http.server import HTTPServer,BaseHTTPRequestHandler
import io,traceback,random
from fastapi import HTTPException
random.seed(42);np.random.seed(42)
def solve(x):
 if 'depth' in x:
  clean,xyz,n=process(**x)
  return dict(clean=clean,xyz=xyz,removed=n)
 q=x['q']; scene=x['scene']
 req=sv.PlanRequest(base_frame='base',model='panda',joint_positions={'arm':q.tolist()},joint_names={'arm':['panda_joint'+str(i) for i in range(1,8)]},base_transforms={'arm':np.eye(4).tolist()},end_effector_links={'arm':'panda_hand'},scene_points_base64=sv.encode_numpy(scene.astype('float32')),voxel_size_m=.012,interpolation_dt_s=.025,arm='arm',target=dict(type='pose',position=x['pos'].tolist(),quaternion_wxyz=x['quat'].tolist(),frame='base'))
 pl=sv._planner(req)
 pl.reset_seed()
 js=sv._state(req,pl)
 fk=lambda a:pl.compute_kinematics(a).tool_poses.to_dict()['panda_hand'].get_matrix().detach().cpu().numpy().reshape(-1,4,4)
 initial=fk(js)
 try:
  z=pl.plan_pose(sv._goal(req,{'arm':req.target},pl,js),js)
  path,dt,names=sv._trajectory(z,planner=pl,current=js)
  path=path[:,[names.index(k) for k in pl.joint_names]];names=list(pl.joint_names)
  from curobo.types import JointState as J
  mats=fk(J.from_position(torch.tensor(path.copy(),dtype=torch.float32,device='cuda'),joint_names=names))
  return dict(path=path,mats=mats,initial=initial)
 except HTTPException as err:
  return dict(failed=str(err.detail),initial=initial)
class H(BaseHTTPRequestHandler):
 def do_POST(self):
  try:
   a=np.load(io.BytesIO(self.rfile.read(int(self.headers['Content-Length']))),allow_pickle=False)
   buf=io.BytesIO();np.savez(buf,**solve(dict(a)))
   self.send_response(200);self.end_headers();self.wfile.write(buf.getvalue())
  except Exception:
   traceback.print_exc();self.send_error(500)
HTTPServer(('127.0.0.1',12418),H).serve_forever()
