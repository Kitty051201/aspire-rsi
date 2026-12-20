import os,sys,random,traceback,time,numpy as np,torch
from pathlib import Path
from PIL import Image
random.seed(37);np.random.seed(37);torch.manual_seed(37)
torch.backends.cudnn.benchmark=False
kind=sys.argv[1]
root=Path(os.environ['BUS'])
if kind=='dino':
 from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
 path=os.environ['DINO']
 proc=AutoProcessor.from_pretrained(path,local_files_only=True)
 model=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True).eval().cuda()
 def run(rgb):
  x=proc(images=Image.fromarray(rgb),text='coffee pot. moka pot. stove. hand. bottle.',return_tensors='pt').to('cuda')
  out=model(**x)
  p=out.logits[0].sigmoid().max(-1).values
  k=p.topk(15).indices
  return dict(det=torch.cat([out.pred_boxes[0,k],p[k,None]],1).cpu().numpy())
elif kind=='sam':
 from cap_harness.providers.sam3 import service as v
 v._MODEL=v.build_sam3_image_model(enable_inst_interactivity=True,device='cuda',checkpoint_path=os.environ['SAM'],load_from_HF=False).cuda().eval()
 v._PROCESSOR=v.Sam3Processor(v._MODEL,device='cuda',confidence_threshold=.15)
 def run(rgb):
  ret={}
  with torch.autocast('cuda',dtype=torch.bfloat16):
   img=v._PROCESSOR.set_image(Image.fromarray(rgb))
   for name,prompt in [('pot','moka pot'),('stove','stove'),('hand','human arm'),('bottle','bottle')]:
    v._PROCESSOR.reset_all_prompts(img)
    out=v._PROCESSOR.set_text_prompt(state=img,prompt=prompt)
    ret[name]=out['masks'].reshape(-1,*rgb.shape[:2]).cpu().numpy()>0
    ret[name+'score']=out['scores'].float().cpu().numpy().flatten()
  return ret
else:
 from planner import run
print('READY',flush=True)
while not (root/'stop').exists():
 req=root/(kind+'.in')
 if not req.exists():time.sleep(.05);continue
 try:
  with np.load(req) as f: args=dict(f)
  with torch.set_grad_enabled(kind=='plan'):ret=run(**args)
 except Exception as x:
  traceback.print_exc();ret=dict(error=traceback.format_exc())
 req.unlink()
 with open(root/(kind+'.tmp'),'wb') as f:np.savez(f,**ret)
 os.replace(root/(kind+'.tmp'),root/(kind+'.out'))
