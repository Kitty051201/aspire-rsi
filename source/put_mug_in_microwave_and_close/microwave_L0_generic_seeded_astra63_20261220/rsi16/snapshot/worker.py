import os,sys,traceback,base64,pickle,random,numpy as np,torch
from PIL import Image
from multiprocessing.connection import Connection
conn=Connection(int(sys.argv[2]));kind=sys.argv[1]
torch.manual_seed(0);np.random.seed(0);random.seed(0)
torch.backends.cudnn.benchmark=False
if kind=='dino':
 from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
 path='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'
 proc=AutoProcessor.from_pretrained(path,local_files_only=True)
 model=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True).eval().requires_grad_(False).cuda()
 def run(im):
  x=proc(images=Image.fromarray(im),text='a mug. a microwave oven. a microwave door. a handle.',return_tensors='pt').to('cuda')
  r=proc.post_process_grounded_object_detection(model(**x),x.input_ids,threshold=.14,text_threshold=.17,target_sizes=[im.shape[:2]])[0]
  return [(str(l),float(s),b.cpu().numpy()) for l,s,b in zip(r.get('text_labels',r['labels']),r['scores'],r['boxes'])]
elif kind=='sam':
 from cap_harness.providers.sam3 import service as sam
 sam._DEVICE='cuda'
 sam._MODEL=sam.build_sam3_image_model(enable_inst_interactivity=True,device='cuda',checkpoint_path=os.environ['CAP_HARNESS_SAM3_CHECKPOINT'],load_from_HF=False).eval().requires_grad_(False)
 sam._PROCESSOR=sam.Sam3Processor(sam._MODEL,device='cuda',confidence_threshold=0.)
 def run(im,prompts):
  out={}
  for p in prompts:
   r=sam._segment_text(Image.fromarray(im),p)
   out[p]=[(v.score,np.frombuffer(base64.b64decode(v.mask_base64),bool).reshape(v.shape)) for v in r.results if v.score>.08]
  return out
else:
 from depth import *
 names=['panda_joint'+str(i+1) for i in range(7)]
 def fk(q):
  js=JointState.from_position(t(np.atleast_2d(q)),joint_names=names)
  poses=robot.kinematics.compute_kinematics(js).tool_poses.to_dict()['panda_hand']
  return poses.position.reshape(-1,3).cpu().numpy(),poses.quaternion.reshape(-1,4).cpu().numpy()
 def run(op,*a):
  if op=='depth':return process(*a)
  if op=='fk':return fk(*a)
  q,pts,p,w=a
  req=cu.PlanRequest(model='panda',base_frame='base',joint_positions={'arm':q.tolist()},joint_names={'arm':names},base_transforms={'arm':np.eye(4).tolist()},end_effector_links={'arm':'panda_hand'},arm='arm',target=cu.Target(type='pose',position=p.tolist(),quaternion_wxyz=w.tolist(),frame='base'),scene_points_base64=cu.encode_numpy(pts.astype('float32')),voxel_size_m=.009,interpolation_dt_s=.025)
  try:r=cu._plan(req)
  except cu.HTTPException as err:
   if err.status_code==422:return str(err.detail)[:500]
   raise
  return fk(cu.decode_numpy(r.joint_positions_base64))
print(kind,'ready',flush=True)
while True:
 try:a=conn.recv()
 except EOFError:break
 try:
  with torch.set_grad_enabled(kind=='curobo'):conn.send((True,run(*a)))
 except Exception:conn.send((False,traceback.format_exc()))


