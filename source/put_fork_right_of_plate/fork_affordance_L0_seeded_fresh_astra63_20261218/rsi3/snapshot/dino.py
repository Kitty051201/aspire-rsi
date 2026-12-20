from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
import json,io,base64,torch,random,numpy as np,glob
from PIL import Image
from http.server import HTTPServer,BaseHTTPRequestHandler
random.seed(0);np.random.seed(0);torch.manual_seed(0)
path=glob.glob('/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/*')[0]
proc=AutoProcessor.from_pretrained(path,local_files_only=True)
model=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True).cuda().eval().requires_grad_(False)
class Handler(BaseHTTPRequestHandler):
 @torch.inference_mode()
 def do_POST(self):
  a=json.loads(self.rfile.read(int(self.headers['content-length'])))
  im=Image.open(io.BytesIO(base64.b64decode(a['image_base64']))).convert('RGB')
  inputs=proc(images=im,text='a fork. a plate. a milk carton. a brownie.',return_tensors='pt').to('cuda')
  result=proc.post_process_grounded_object_detection(model(**inputs),inputs.input_ids,threshold=.14,text_threshold=.18,target_sizes=[im.size[::-1]])[0]
  self.send_response(200);self.end_headers();self.wfile.write(json.dumps({k:result[k] for k in ('boxes','scores','text_labels')},default=lambda x:x.tolist()).encode())
HTTPServer(('127.0.0.1',12612),Handler).serve_forever()
