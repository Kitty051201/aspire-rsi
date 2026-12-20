import sys,os,torch,glob,base64,io,json,random,numpy as np
from PIL import Image
from http.server import BaseHTTPRequestHandler,HTTPServer
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
random.seed(0);np.random.seed(0);torch.manual_seed(0)
p=glob.glob('/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/*')[0]
print(p)
proc=AutoProcessor.from_pretrained(p,local_files_only=True)
model=AutoModelForZeroShotObjectDetection.from_pretrained(p,local_files_only=True).eval().cuda().requires_grad_(False)
class Handler(BaseHTTPRequestHandler):
 @torch.inference_mode()
 def do_POST(self):
  a=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  im=Image.open(io.BytesIO(base64.b64decode(a['image_base64']))).convert('RGB')
  x=proc(images=im,text=a['text_prompt'],return_tensors='pt').to('cuda')
  pred=proc.post_process_grounded_object_detection(model(**x),x.input_ids,threshold=.14,text_threshold=.17,target_sizes=[im.size[::-1]])[0]
  out=json.dumps([dict(box=b.tolist(),score=float(s),label=l) for b,s,l in zip(pred['boxes'],pred['scores'],pred['text_labels'])]).encode()
  self.send_response(200);self.end_headers();self.wfile.write(out)
HTTPServer(('127.0.0.1',12612),Handler).serve_forever()
