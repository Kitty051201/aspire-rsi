import sys,os,random,torch,numpy as np,traceback
from multiprocessing.connection import Connection
from PIL import Image
torch.manual_seed(0);np.random.seed(0);random.seed(0)
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False
mode=sys.argv[1]
conn=Connection(int(sys.argv[2]))
if mode=='sam':
 from cap_harness.providers.sam3 import service as sm
 model=sm.build_sam3_image_model(enable_inst_interactivity=True,device='cuda',checkpoint_path=os.environ['CAP_HARNESS_SAM3_CHECKPOINT'],load_from_HF=False).eval()
 proc=sm.Sam3Processor(model,device='cuda',confidence_threshold=.15)
 def work(x):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   state=proc.set_image(Image.fromarray(x))
   out=[]
   for label in ['bowl','plate','stove','burner']:
    proc.reset_all_prompts(state)
    a=proc.set_text_prompt(state=state,prompt=label)
    for m,s in zip(a['masks'],a['scores']):out.append((label,float(s),m.cpu().numpy().squeeze()>0))
   return out
elif mode=='dino':
 from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
 p='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'
 proc=AutoProcessor.from_pretrained(p,local_files_only=True)
 model=AutoModelForZeroShotObjectDetection.from_pretrained(p,local_files_only=True).to('cuda').eval()
 def work(x):
  y=proc(images=Image.fromarray(x),text='bowl. plate. stove. burner.',return_tensors='pt').to('cuda')
  pred=model(**y)
  args=dict(target_sizes=[x.shape[:2]],text_threshold=.2)
  try:a=proc.post_process_grounded_object_detection(pred,y.input_ids,threshold=.15,**args)[0]
  except TypeError:a=proc.post_process_grounded_object_detection(pred,y.input_ids,box_threshold=.15,**args)[0]
  return [(str(l),float(s),b.tolist()) for l,s,b in zip(a.get('text_labels',a.get('labels')),a['scores'],a['boxes'])]
else:
 from depth import Depth,tensor,JointState
 from cap_harness.providers.curobo import service as cu
 from scipy.spatial.transform import Rotation
 dep=Depth()
 kin=dep.seg.kinematics
 def fk(q):
  a=kin.compute_kinematics(JointState.from_position(tensor(q),joint_names=kin.joint_names))
  t=a.tool_poses.to_dict()['panda_hand']
  return t.position.cpu().numpy().reshape(-1,3),Rotation.from_quat(np.roll(t.quaternion.cpu().numpy().reshape(-1,4),-1,axis=1)).as_matrix(),a.robot_spheres.cpu().numpy().reshape(len(q),-1,4)
 def work(x):
  if x[0]=='depth':return dep.process(*x[1:])
  if x[0]=='fk':return fk(x[1])
  _,q,p,R,pts=x
  req=cu.PlanRequest(base_frame='base',model='panda',joint_positions={'arm':q.tolist()},joint_names={'arm':list(kin.joint_names)},base_transforms={'arm':np.eye(4).tolist()},end_effector_links={'arm':'panda_hand'},scene_points_base64=cu.encode_numpy(pts.astype('f')),voxel_size_m=.009,arm='arm',target=cu.Target(type='pose',position=p.tolist(),quaternion_wxyz=np.roll(Rotation.from_matrix(R).as_quat(),1).tolist()))
  torch.manual_seed(0)
  try:result=cu._plan(req)
  except cu.HTTPException as e:
   if e.status_code==422:return str(e.detail)[:420]
   raise
  path=cu.decode_numpy(result.joint_positions_base64)
  return fk(path)
while True:
 try:x=conn.recv()
 except EOFError:break
 if x is None:break
 try:
  with torch.set_grad_enabled(mode=='cu'):conn.send(work(x))
 except Exception:conn.send(RuntimeError(traceback.format_exc()))
