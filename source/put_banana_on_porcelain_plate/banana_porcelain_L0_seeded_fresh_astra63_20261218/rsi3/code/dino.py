import torch,io,base64,json,random,numpy as np
from http.server import HTTPServer,BaseHTTPRequestHandler
from PIL import Image
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
torch.manual_seed(0);np.random.seed(0);random.seed(0)
name='IDEA-Research/grounding-dino-base'
p=AutoProcessor.from_pretrained(name,local_files_only=True)
m=AutoModelForZeroShotObjectDetection.from_pretrained(name,local_files_only=True).eval().cuda()
class Handler(BaseHTTPRequestHandler):
    @torch.inference_mode()
    def do_POST(self):
        img=Image.open(io.BytesIO(base64.b64decode(self.rfile.read(int(self.headers['Content-Length']))))).convert('RGB')
        x=p(images=img,text='banana. plate. human hand.',return_tensors='pt').to('cuda')
        y=m(**x)
        out=p.post_process_grounded_object_detection(y,x.input_ids,threshold=.18,text_threshold=.16,target_sizes=[img.size[::-1]])[0]
        b=json.dumps({k:v.tolist() if torch.is_tensor(v) else v for k,v in out.items() if k!='labels'}).encode()
        self.send_response(200);self.end_headers();self.wfile.write(b)
HTTPServer(('127.0.0.1',12412),Handler).serve_forever()
