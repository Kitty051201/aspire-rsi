from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
import numpy as np,torch,random
from PIL import Image
torch.manual_seed(17);random.seed(17);np.random.seed(17)
path='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-tiny/snapshots/a2bb814dd30d776dcf7e30523b00659f4f141c71'
proc=AutoProcessor.from_pretrained(path,local_files_only=True)
model=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True).eval().cuda()
@torch.inference_mode()
def predict(rgb):
 inp=proc(images=Image.fromarray(rgb),text='bowl. hand. box.',return_tensors='pt').to('cuda')
 out=model(**inp)
 a=proc.post_process_grounded_object_detection(out,inp.input_ids,threshold=.16,text_threshold=.15,target_sizes=[rgb.shape[:2]])[0]
 ans=list(zip(a['text_labels'],a['scores'].tolist(),a['boxes'].tolist()));print(ans[:10]);return ans
if __name__=='__main__':predict(np.load('public.npz')['rgb'])
