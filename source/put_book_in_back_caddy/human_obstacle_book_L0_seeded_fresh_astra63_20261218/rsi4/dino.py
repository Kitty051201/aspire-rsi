from http.server import BaseHTTPRequestHandler,HTTPServer
import os,torch,json,base64,io
from PIL import Image
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
torch.manual_seed(42)
p=AutoProcessor.from_pretrained(os.environ['DINO'],local_files_only=True)
m=AutoModelForZeroShotObjectDetection.from_pretrained(os.environ['DINO'],local_files_only=True).eval().cuda()
class Handler(BaseHTTPRequestHandler):
 @torch.no_grad()
 def do_POST(self):
  data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  im=Image.open(io.BytesIO(base64.b64decode(data['image_base64'])))
  inputs=p(images=im,text=data['text_prompt'],return_tensors='pt').to('cuda')
  out=m(**inputs)
  kw=dict(text_threshold=.18,target_sizes=[im.size[::-1]])
  try:det=p.post_process_grounded_object_detection(out,inputs.input_ids,threshold=.13,**kw)[0]
  except TypeError:det=p.post_process_grounded_object_detection(out,inputs.input_ids,box_threshold=.13,**kw)[0]
  result=[(b.tolist(),float(s),l) for b,s,l in zip(det['boxes'],det['scores'],det.get('text_labels',det['labels']))]
  self.send_response(200);self.end_headers();self.wfile.write(json.dumps(result).encode())
HTTPServer(('127.0.0.1',12412),Handler).serve_forever()
