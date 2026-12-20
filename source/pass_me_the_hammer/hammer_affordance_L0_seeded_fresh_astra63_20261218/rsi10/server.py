import sys,os,random,json,traceback,io
import torch,numpy as np
from PIL import Image
from http.server import HTTPServer,BaseHTTPRequestHandler
kind=sys.argv[1]
torch.manual_seed(42);np.random.seed(42);random.seed(42)
torch.set_grad_enabled(kind=="plan")
if kind=='dino':
 from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
 path='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'
 processor=AutoProcessor.from_pretrained(path,local_files_only=True)
 model=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True).eval().cuda()
 def call(rgb):
  b=processor(images=Image.fromarray(rgb),text='hammer. mallet.',return_tensors='pt').to('cuda')
  r=processor.post_process_grounded_object_detection(model(**b),b.input_ids,threshold=.08,text_threshold=.12,target_sizes=[rgb.shape[:2]])[0]
  return dict(box=r['boxes'].cpu().numpy(),scores=r['scores'].cpu().numpy())
elif kind=='sam':
 from cap_harness.providers.sam3 import service as s
 import base64
 model=s.build_sam3_image_model(enable_inst_interactivity=True,device='cuda',checkpoint_path=os.environ['CAP_HARNESS_SAM3_CHECKPOINT'],load_from_HF=False).eval()
 s._PROCESSOR=s.Sam3Processor(model,device='cuda',confidence_threshold=0.)
 def call(rgb):
  r=s._segment_text(Image.fromarray(rgb),'hammer').results
  return dict(masks=np.array([np.frombuffer(base64.b64decode(x.mask_base64),np.bool_).reshape(x.shape) for x in r]),scores=np.array([x.score for x in r]))
else:
 from cap_harness.providers.curobo import service as p
 from curobo._src.perception.filter_depth import FilterDepth
 from curobo._src.perception.robot_segmenter import RobotSegmenter,JointState,CameraObservation
 from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
 from curobo.types import Pose
 def t(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
 names=[f'panda_joint{i}' for i in range(1,8)]
 filt=FilterDepth((320,320),depth_minimum_distance=.05,depth_maximum_distance=2.,flying_pixel_threshold=.045,bilateral_kernel_size=None)
 test=t(np.ones((1,320,320)));test[:,10:100,20:26]=.85;test[:,30,50]=0;test[:,50,50]=.5
 _,keep=filt(test)
 print('thin',keep[:,10:100,20:26].sum(),'invalid',keep[:,30,50],'fly',keep[:,50,50])
 seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.018,use_cuda_graph=False)
 seg._ops_dtype=torch.float32
 mapper=Mapper(MapperCfg(extent_meters_xyz=(1.6,1.6,1.2),grid_center=t([.35,0,.25]),voxel_size=.006,image_height=320,image_width=320))
 def call(q,rgb=None,depth=None,K=None,pos=None,quat=None,cloud=None,seed=None):
  if depth is not None:
   d,valid=filt(t(depth)[None])
   cam=CameraObservation(rgb_image=torch.as_tensor(rgb,device="cuda")[None],depth_image=d,depth_to_meter=1.,intrinsics=t(K)[None],pose=Pose(position=t(pos)[None],quaternion=t(quat)[None]))
   seg.update_camera_projection(cam)
   mask,clean=seg.get_robot_mask(cam,JointState(position=t(q)[None],joint_names=names))
   cam.depth_image=clean
   mapper.reset();mapper.integrate(camera_observation=cam)
   cloud=mapper.extract_occupied_voxels(surface_only=True).centers.cpu().numpy()
   return dict(depth=clean[0].cpu().numpy(),cloud=cloud,robot=mask.sum().item(),valid=valid.sum().item())
  torch.manual_seed(int(seed));np.random.seed(int(seed));random.seed(int(seed))
  req=p.PlanRequest(base_frame='base',model='panda',joint_positions={'primary':q.tolist()},joint_names={'primary':names},base_transforms={'primary':np.eye(4).tolist()},end_effector_links={'primary':'panda_hand'},scene_points_base64=p.encode_numpy(cloud.astype('float32')),voxel_size_m=.008,interpolation_dt_s=.05,arm='primary',target=p.Target(type='pose',position=pos.tolist(),quaternion_wxyz=quat.tolist(),frame='base'))
  try:
   r=p._plan(req)
   return dict(route=p.decode_numpy(r.joint_positions_base64),dt=r.dt_s)
  except p.HTTPException as e:
   if e.status_code==422:return dict(failed=str(e.detail))
   raise
class Handler(BaseHTTPRequestHandler):
 def do_POST(self):
  try:
   args=np.load(io.BytesIO(self.rfile.read(int(self.headers['Content-Length']))),allow_pickle=False)
   out=io.BytesIO();np.savez(out,**call(**args));self.send_response(200);self.end_headers();self.wfile.write(out.getvalue())
  except Exception:
   traceback.print_exc();self.send_error(500)
print('ready',kind)
HTTPServer(('127.0.0.1',dict(dino=12412,sam=12414,plan=12418)[kind]),Handler).serve_forever()

