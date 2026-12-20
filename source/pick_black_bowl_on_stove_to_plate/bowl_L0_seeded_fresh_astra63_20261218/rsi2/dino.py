import torch,numpy as np,random,json,base64,io
from pathlib import Path
from http.server import BaseHTTPRequestHandler,HTTPServer
from PIL import Image
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
torch.manual_seed(0);np.random.seed(0);random.seed(0)
root=next(Path('/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots').iterdir())
processor=AutoProcessor.from_pretrained(root,local_files_only=True)
model=AutoModelForZeroShotObjectDetection.from_pretrained(root,local_files_only=True).eval().to('cuda')
print(root,model.__class__)
class Handler(BaseHTTPRequestHandler):
 def do_POST(self):
  data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  image=Image.open(io.BytesIO(base64.b64decode(data['image_base64']))).convert('RGB')
  inputs=processor(images=image,text=data['text_prompt'],return_tensors='pt').to('cuda')
  with torch.no_grad():outputs=model(**inputs)
  b=processor.post_process_grounded_object_detection(outputs,inputs.input_ids,threshold=.16,text_threshold=.16,target_sizes=[image.size[::-1]])[0]
  out=json.dumps(list(zip(b['text_labels'],b['scores'].tolist(),b['boxes'].tolist()))).encode()
  self.send_response(200);self.end_headers();self.wfile.write(out)
HTTPServer(('127.0.0.1',12412),Handler).serve_forever()
