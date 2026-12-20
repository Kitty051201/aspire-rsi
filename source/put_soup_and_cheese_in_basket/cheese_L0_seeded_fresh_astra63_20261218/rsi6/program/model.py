import sys,numpy as np,torch,random,json,os
from PIL import Image
random.seed(13);np.random.seed(13);torch.manual_seed(13)
torch.backends.cudnn.benchmark=False
torch.set_grad_enabled(False)
mode=sys.argv[1]
if mode=='dino':
 from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
 path='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-tiny/snapshots/a2bb814dd30d776dcf7e30523b00659f4f141c71'
 proc=AutoProcessor.from_pretrained(path,local_files_only=True)
 model=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True).to('cuda').eval()
else:
 from cap_harness.providers.sam3 import service as s
 s._DEVICE='cuda'
 s._MODEL=s.build_sam3_image_model(enable_inst_interactivity=True,device='cuda',checkpoint_path=os.environ['CAP_HARNESS_SAM3_CHECKPOINT'],load_from_HF=False).eval()
 s._PROCESSOR=s.Sam3Processor(s._MODEL,device='cuda',confidence_threshold=0.)
print('READY',flush=True)
for line in sys.stdin:
 path,prompts=json.loads(line)
 image=Image.open(path).convert('RGB')
 if mode=='dino':
  inputs=proc(images=image,text='. '.join(prompts)+'.',return_tensors='pt').to('cuda')
  output=model(**inputs)
  res=proc.post_process_grounded_object_detection(output,inputs.input_ids,threshold=.12,text_threshold=.14,target_sizes=[image.size[::-1]])[0]
  data=[[a,float(b),c.tolist()] for a,b,c in zip(res['text_labels'],res['scores'],res['boxes'])]
 else:
  data=[]
  with torch.autocast('cuda',dtype=torch.bfloat16):
   state=s._PROCESSOR.set_image(image)
   for prompt in prompts:
    s._PROCESSOR.reset_all_prompts(state)
    r=s._PROCESSOR.set_text_prompt(state=state,prompt=prompt)
    for i in r['scores'].flatten().argsort(descending=True)[:6]:
     conf=float(r['scores'].flatten()[i])
     if conf<.05:break
     data.append([prompt,conf,r['boxes'][i].flatten().tolist(),s._encode_raw(s._to_numpy(r['masks'][i]).reshape(image.height,image.width)>0)])
 print('OUT '+json.dumps(data),flush=True)
