import sys,os,random,numpy as np,torch,traceback
from multiprocessing.connection import Listener
from PIL import Image
random.seed(10);torch.manual_seed(10);np.random.seed(10)
torch.set_grad_enabled(False)
mode=sys.argv[1]
if mode=='dino':
 from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
 path='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'
 proc=AutoProcessor.from_pretrained(path,local_files_only=True)
 net=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True).cuda().eval()
 def run(rgb,text):
  inp=proc(images=Image.fromarray(rgb),text=text,return_tensors='pt').to('cuda')
  pred=net(**inp)
  out=proc.post_process_grounded_object_detection(pred,inp.input_ids,target_sizes=[rgb.shape[:2]],text_threshold=.19,threshold=.15)[0]
  return [(float(a),b.cpu().numpy(),c) for a,b,c in zip(out['scores'],out['boxes'],out.get('text_labels',out['labels']))]
if mode=='sam':
 from cap_harness.providers.sam3.service import build_sam3_image_model,Sam3Processor
 net=build_sam3_image_model(enable_inst_interactivity=True,device='cuda',checkpoint_path='/data20t/embodied/why/aspire/models/sam3/sam3.pt',load_from_HF=False).eval()
 proc=Sam3Processor(net,device='cuda',confidence_threshold=.08)
 def run(rgb,prompts):
  with torch.autocast('cuda',torch.bfloat16):
   st=proc.set_image(Image.fromarray(rgb))
   out={}
   for p in prompts:
    proc.reset_all_prompts(st)
    x=proc.set_text_prompt(state=st,prompt=p)
    out[p]=sorted([(float(a),b.squeeze().cpu().numpy()>0) for a,b in zip(x['scores'],x['masks'])],key=lambda a:-a[0])[:6]
   return out
if mode=='cu':
 torch.set_grad_enabled(True)
 from curobo._src.perception.robot_segmenter import RobotSegmenter,JointState,CameraObservation
 from curobo._src.perception.filter_depth import FilterDepth
 from curobo._src.perception.mapper.mapper import Mapper,MapperCfg
 from curobo._src.types.pose import Pose
 from cap_harness.providers.curobo import service as svc
 assert not svc._collision_disabled('panda')
 seg=RobotSegmenter.from_robot_file('franka.yml',distance_threshold=.018,use_cuda_graph=False)
 flt=FilterDepth((384,384),depth_minimum_distance=.035,depth_maximum_distance=2.,flying_pixel_threshold=.045,bilateral_kernel_size=3,bilateral_sigma_depth=.005)
 mapper=Mapper(MapperCfg(extent_meters_xyz=(1.28,1.28,1.28),grid_center=torch.tensor([.4,0,.25],device='cuda'),voxel_size=.005,image_height=384,image_width=384))
 def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
 def js(q):return JointState.from_position(tensor(q).reshape(-1,7),joint_names=seg.kinematics.joint_names)
 def fk(q):
  a=seg.kinematics.compute_kinematics(js(q))
  return a.tool_poses.to_dict()['panda_hand'].get_matrix().cpu().numpy().reshape(-1,4,4),a.robot_spheres.cpu().numpy().reshape(len(q),-1,4)
 def mapping(o):
  mapper.reset()
  d,valid=flt(tensor(o['depth'])[None])
  cam=CameraObservation(depth_image=d,rgb_image=torch.tensor(o['rgb'],device='cuda')[None],intrinsics=tensor(o['K'])[None],pose=Pose.from_matrix(tensor(o['T'])[None]),depth_to_meter=1.)
  seg.update_camera_projection(cam)
  mask,cam.depth_image=seg.get_robot_mask(cam,js(o['q']))
  mapper.integrate(cam)
  vox=mapper.extract_occupied_voxels(surface_only=True).centers.cpu().numpy()
  return cam.depth_image[0].cpu().numpy(),vox,(int(valid.sum()),int(mask.sum())),fk([o['q']])[0][0]
 def run(op,*args):
  if op=='reset':
   torch.manual_seed(10);random.seed(10);np.random.seed(10)
   for planner in svc._PLANNERS.values():planner.reset_seed()
   return True
  if op=='map':return mapping(*args)
  if op=='fk':return fk(*args)
  q,cloud,pos,quat=args
  r=svc.PlanRequest(base_frame='base',model='panda',joint_positions={'arm':q.tolist()},joint_names={'arm':seg.kinematics.joint_names},base_transforms={'arm':np.eye(4).tolist()},end_effector_links={'arm':'panda_hand'},scene_points_base64=svc.encode_numpy(cloud.astype('f')),voxel_size_m=.01,arm='arm',target=svc.Target(type='pose',position=list(pos),quaternion_wxyz=list(quat),frame='base'))
  try:return fk(svc.decode_numpy(svc._plan(r).joint_positions_base64))
  except svc.HTTPException as ex:
   if ex.status_code==422:return str(ex.detail)[:450]
   raise
print('READY',mode)
with Listener(('127.0.0.1',int(sys.argv[2])),authkey=open('.key','rb').read()) as listener:
 while True:
  with listener.accept() as conn:
   args=conn.recv()
   if args is None:break
   try:conn.send(run(*args))
   except Exception:conn.send(traceback.format_exc())
