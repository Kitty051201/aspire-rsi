from cap_harness.providers.sam3.service import Sam3Processor,build_sam3_image_model
import os,torch,numpy as np,random
from PIL import Image
torch.manual_seed(17);random.seed(17);np.random.seed(17)
model=build_sam3_image_model(enable_inst_interactivity=True,device='cuda',checkpoint_path=os.environ['CAP_HARNESS_SAM3_CHECKPOINT'],load_from_HF=False).eval()
proc=Sam3Processor(model,device='cuda',confidence_threshold=.12)
def predict(rgb):
 out={}
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  s=proc.set_image(Image.fromarray(rgb))
  for name in ['bowl','hand','box']:
   v=proc.set_text_prompt(state=s,prompt=name)
   out[name]=[(float(r),m.squeeze().cpu().numpy().astype(bool)) for r,m in zip(v['scores'],v['masks'])]
   print(name,[(round(r,2),int(m.sum()),np.round(np.mean(np.where(m),axis=1)).tolist()) for r,m in out[name]])
 return out
if __name__=='__main__':predict(np.load('public.npz')['rgb'])
