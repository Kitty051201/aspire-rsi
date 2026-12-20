import torch,sys,numpy as np,io,json,random
from PIL import Image
from http.server import HTTPServer,BaseHTTPRequestHandler
torch.manual_seed(0); random.seed(0);np.random.seed(0)
torch.backends.cudnn.benchmark=False
if sys.argv[1]=='sam':
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    model=build_sam3_image_model(device='cuda',checkpoint_path=sys.argv[2],load_from_HF=False).eval()
    processor=Sam3Processor(model,device='cuda',confidence_threshold=.15)
    def predict(im,box):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            st=processor.set_image(im)
            r=processor.add_geometric_prompt(box,True,st) if box else processor.set_text_prompt(state=st,prompt='mug')
            return dict(masks=r['masks'].cpu().numpy().reshape(-1,im.height,im.width)>0,scores=r['scores'].float().cpu().numpy())
else:
    from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
    processor=AutoProcessor.from_pretrained(sys.argv[2],local_files_only=True)
    model=AutoModelForZeroShotObjectDetection.from_pretrained(sys.argv[2],local_files_only=True).to('cuda').eval()
    def predict(im,box):
        x=processor(images=im,text='blue mug .',return_tensors='pt').to('cuda')
        r=processor.post_process_grounded_object_detection(model(**x),x.input_ids,threshold=.14,text_threshold=.15,target_sizes=[im.size[::-1]])[0]
        return dict(boxes=r['boxes'].cpu().numpy(),scores=r['scores'].cpu().numpy())
class Handler(BaseHTTPRequestHandler):
    @torch.inference_mode()
    def do_POST(self):
        im=Image.open(io.BytesIO(self.rfile.read(int(self.headers['Content-Length'])))).convert('RGB')
        buf=io.BytesIO()
        np.savez_compressed(buf,**predict(im,json.loads(self.headers.get('Box','null'))))
        self.send_response(200);self.end_headers();self.wfile.write(buf.getvalue())
HTTPServer(('127.0.0.1',int(sys.argv[3])),Handler).serve_forever()
