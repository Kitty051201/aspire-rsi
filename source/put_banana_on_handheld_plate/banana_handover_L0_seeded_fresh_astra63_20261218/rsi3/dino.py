import torch,base64,io,json
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from http.server import BaseHTTPRequestHandler,HTTPServer
torch.manual_seed(42)
root='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'
p=AutoProcessor.from_pretrained(root,local_files_only=True)
m=AutoModelForZeroShotObjectDetection.from_pretrained(root,local_files_only=True).eval().cuda().requires_grad_(False)
class H(BaseHTTPRequestHandler):
 @torch.inference_mode()
 def do_POST(self):
  im=Image.open(io.BytesIO(base64.b64decode(self.rfile.read(int(self.headers['Content-Length']))))).convert('RGB')
  x=p(images=im,text='banana. plate. apple. human hand.',return_tensors='pt').to('cuda')
  o=p.post_process_grounded_object_detection(m(**x),x.input_ids,threshold=.18,text_threshold=.18,target_sizes=[im.size[::-1]])[0]
  self.send_response(200);self.end_headers()
  self.wfile.write(json.dumps(list(zip(o['text_labels'],o['scores'].tolist(),o['boxes'].tolist()))).encode())
HTTPServer(('127.0.0.1',12412),H).serve_forever()
