import os,base64,io,json,random
import torch,numpy as np
from http.server import HTTPServer,BaseHTTPRequestHandler
from PIL import Image
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
random.seed(42);torch.manual_seed(42);np.random.seed(42)
path=os.environ['DETECTOR']
proc=AutoProcessor.from_pretrained(path,local_files_only=True)
model=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True).eval().requires_grad_(False).cuda()
class Handler(BaseHTTPRequestHandler):
 def do_POST(self):
  img=Image.open(io.BytesIO(self.rfile.read(int(self.headers['Content-Length'])))).convert('RGB')
  data=proc(images=img,text='kitchen knife. knife handle.',return_tensors='pt').to('cuda')
  with torch.inference_mode():
   y=model(**data)
   r=proc.post_process_grounded_object_detection(y,data.input_ids,threshold=.12,text_threshold=.18,target_sizes=[img.size[::-1]])[0]
  body=json.dumps(dict(boxes=r['boxes'].tolist(),scores=r['scores'].tolist(),labels=r['text_labels'])).encode()
  self.send_response(200);self.end_headers();self.wfile.write(body)
HTTPServer(('127.0.0.1',12612),Handler).serve_forever()

