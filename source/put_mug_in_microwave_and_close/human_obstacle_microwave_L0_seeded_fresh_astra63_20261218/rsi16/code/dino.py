import torch,json,base64,io
from PIL import Image
from http.server import BaseHTTPRequestHandler,HTTPServer
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
root='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'
torch.manual_seed(0)
processor=AutoProcessor.from_pretrained(root,local_files_only=True)
model=AutoModelForZeroShotObjectDetection.from_pretrained(root,local_files_only=True).cuda().eval()
class H(BaseHTTPRequestHandler):
 @torch.inference_mode()
 def do_POST(self):
  d=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  img=Image.open(io.BytesIO(base64.b64decode(d['image_base64']))).convert('RGB')
  inp=processor(images=img,text=d['text_prompt'],return_tensors='pt').to('cuda')
  out=model(**inp)
  res=processor.post_process_grounded_object_detection(out,inp.input_ids,threshold=.18,text_threshold=.2,target_sizes=[img.size[::-1]])[0]
  data=json.dumps([(label,box.tolist(),float(score)) for label,box,score in zip(res['text_labels'],res['boxes'],res['scores'])]).encode()
  self.send_response(200);self.end_headers();self.wfile.write(data)
HTTPServer(('127.0.0.1',12812),H).serve_forever()
