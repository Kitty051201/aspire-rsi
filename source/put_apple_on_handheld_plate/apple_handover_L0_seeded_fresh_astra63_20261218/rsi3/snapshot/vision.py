from rpc import api
import sys,os,torch,numpy as np,random
from PIL import Image
torch.manual_seed(0);np.random.seed(0);random.seed(0)
if sys.argv[1]=='dino':
 from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
 name='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'
 p=AutoProcessor.from_pretrained(name,local_files_only=True)
 model=AutoModelForZeroShotObjectDetection.from_pretrained(name,local_files_only=True).eval().cuda()
 @torch.inference_mode()
 def detect(rgb,text):
  inp=p(images=Image.fromarray(rgb),text=text,return_tensors='pt').to('cuda')
  out=model(**inp)
  r=p.post_process_grounded_object_detection(out,inp.input_ids,threshold=.16,text_threshold=.16,target_sizes=[rgb.shape[:2]])[0]
  return [(k,float(s),b.tolist()) for k,s,b in zip(r.get('text_labels',r['labels']),r['scores'],r['boxes'])]
 api(12412,detect)
else:
 from sam3.model_builder import build_sam3_image_model
 from sam3.model.sam3_image_processor import Sam3Processor
 m=build_sam3_image_model(device='cuda',checkpoint_path=os.environ['CAP_HARNESS_SAM3_CHECKPOINT'],load_from_HF=False).eval()
 p=Sam3Processor(m,device='cuda',confidence_threshold=.10)
 @torch.inference_mode()
 def segment(rgb,texts):
  results=[]
  with torch.autocast('cuda',dtype=torch.bfloat16):
   state=p.set_image(Image.fromarray(rgb))
   for t in texts:
    p.reset_all_prompts(state)
    out=p.set_text_prompt(state=state,prompt=t)
    for j in out['scores'].flatten().argsort(descending=True)[:5]:
     results.append((t,float(out['scores'][j]),out['masks'][j].squeeze().cpu().numpy()>0))
  return results
 api(12414,segment)
