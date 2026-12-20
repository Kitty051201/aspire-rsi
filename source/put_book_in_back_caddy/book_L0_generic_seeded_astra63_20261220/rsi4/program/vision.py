import sys,os,torch,random,numpy as np,base64
from PIL import Image
torch.manual_seed(17);random.seed(17);np.random.seed(17)
kind=sys.argv[1]
if kind=='sam':
 from cap_harness.providers.sam3 import service as s
 s._MODEL=s.build_sam3_image_model(enable_inst_interactivity=True,device='cuda',checkpoint_path=os.environ['CAP_HARNESS_SAM3_CHECKPOINT'],load_from_HF=False).to('cuda').eval()
 s._PROCESSOR=s.Sam3Processor(s._MODEL,device='cuda',confidence_threshold=0.)
else:
 from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
 path='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'
 processor=AutoProcessor.from_pretrained(path,local_files_only=True)
 model=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True).eval().cuda()
@torch.inference_mode()
def predict(rgb):
 im=Image.fromarray(rgb);out=[]
 for label in ('book','desk organizer','wooden box'):
  if kind=='sam':
   for z in s._segment_text(im,label).results[:3]:
    out.append((label,z.score,z.box,np.frombuffer(base64.b64decode(z.mask_base64),dtype=bool).reshape(z.shape)))
  else:
   a=processor(images=im,text=label+'.',return_tensors='pt').to('cuda')
   z=processor.post_process_grounded_object_detection(model(**a),a.input_ids,threshold=.08,text_threshold=.1,target_sizes=[im.size[::-1]])[0]
   for score,box in sorted(zip(z['scores'].tolist(),z['boxes'].tolist()),reverse=True)[:4]:out.append((label,score,box,None))
 return out
if __name__=='__main__' and len(sys.argv)==2:
 for l,v,b,m in predict(np.load('compat.npz')['rgb0']):print(l,round(v,3),np.round(b),m.sum() if m is not None else '')
