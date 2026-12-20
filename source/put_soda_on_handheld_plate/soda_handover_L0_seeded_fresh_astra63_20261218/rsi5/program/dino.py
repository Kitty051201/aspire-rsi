from http.server import BaseHTTPRequestHandler,HTTPServer
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
from PIL import Image
import io,torch,numpy as np,random,base64,json,glob
random.seed(0);np.random.seed(0);torch.manual_seed(0)
path,=glob.glob('/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/*')
P=AutoProcessor.from_pretrained(path,local_files_only=True)
M=AutoModelForZeroShotObjectDetection.from_pretrained(path,local_files_only=True).cuda().eval().requires_grad_(False)
class H(BaseHTTPRequestHandler):
 @torch.inference_mode()
 def do_POST(self):
  data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  img=Image.open(io.BytesIO(base64.b64decode(data['image']))).convert('RGB')
  x=P(images=img,text='soda can. human hand. apple.',return_tensors='pt').to('cuda')
  out=P.post_process_grounded_object_detection(M(**x),x.input_ids,threshold=.14,text_threshold=.16,target_sizes=[img.size[::-1]])[0]
  self.send_response(200);self.end_headers()
  self.wfile.write(json.dumps(list(zip(out['text_labels'],out['scores'].tolist(),out['boxes'].tolist()))).encode())
HTTPServer(('127.0.0.1',12612),H).serve_forever()
