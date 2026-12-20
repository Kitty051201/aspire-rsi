import os,sys,random,numpy as np,torch,traceback
from multiprocessing.connection import Listener
from PIL import Image
random.seed(17);np.random.seed(17);torch.manual_seed(17)
kind=sys.argv[1]
if kind=='dino':
 from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
 path='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'
 proc=AutoProcessor.from_pretrained(path,local_files_only=True)
 model=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True).eval().cuda()
 def run(rgb):
  x=proc(images=Image.fromarray(rgb),text='mug. soap bottle. microwave. white box.',return_tensors='pt').to('cuda')
  y=model(**x)
  z=proc.post_process_grounded_object_detection(y,x.input_ids,target_sizes=[rgb.shape[:2]],text_threshold=.2,**({'threshold':.15} if 'threshold' in __import__('inspect').signature(proc.post_process_grounded_object_detection).parameters else {'box_threshold':.15}))[0]
  return list(zip(z.get('text_labels',z['labels']),z['scores'].tolist(),z['boxes'].tolist()))
elif kind=='sam':
 import cap_harness.providers.sam3.service as s
 import base64
 s._DEVICE='cuda'
 s._MODEL=s.build_sam3_image_model(enable_inst_interactivity=True,device='cuda',checkpoint_path='/data20t/embodied/why/aspire/models/sam3/sam3.pt',load_from_HF=False).cuda().eval()
 s._PROCESSOR=s.Sam3Processor(s._MODEL,device='cuda',confidence_threshold=0.)
 def run(rgb,prompt):
  return [(i.score,i.box,np.frombuffer(base64.b64decode(i.mask_base64),bool).reshape(i.shape)) for i in s._segment_text(Image.fromarray(rgb),prompt).results[:4]]
else:
 from depth import run
with Listener(('127.0.0.1',int(sys.argv[2])),authkey=os.environ['MICRO_KEY'].encode()) as server:
 print('ready',kind,flush=True)
 while True:
  with server.accept() as conn:
   try:
    with torch.set_grad_enabled(kind=='plan'):conn.send(run(*conn.recv()))
   except Exception:conn.send(traceback.format_exc())
