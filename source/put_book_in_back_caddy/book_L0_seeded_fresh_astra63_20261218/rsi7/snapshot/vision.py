import os,sys,torch,numpy as np
from PIL import Image
torch.manual_seed(17)
if sys.argv[1]=='sam':
    from cap_harness.providers.sam3 import service as sv
    sv._DEVICE='cuda'
    sv._MODEL=sv.build_sam3_image_model(enable_inst_interactivity=True,device='cuda',checkpoint_path=os.environ['CAP_HARNESS_SAM3_CHECKPOINT'],load_from_HF=False).eval().requires_grad_(False)
    processor=sv.Sam3Processor(sv._MODEL,device='cuda',confidence_threshold=.12)
    @torch.inference_mode()
    def run(rgb,prompts):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            state=processor.set_image(Image.fromarray(rgb))
            out={}
            for p in prompts:
                processor.reset_all_prompts(state)
                r=processor.set_text_prompt(state=state,prompt=p)
                out[p]=[(float(s),m.cpu().numpy().squeeze()>0) for s,m in zip(r['scores'],r['masks'])]
            return out
else:
    from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
    loc='/data20t/embodied/share/inter-nav/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb'
    processor=AutoProcessor.from_pretrained(loc,local_files_only=True)
    model=AutoModelForZeroShotObjectDetection.from_pretrained(loc,local_files_only=True).cuda().eval().requires_grad_(False)
    @torch.inference_mode()
    def run(rgb,prompts):
        ins=processor(images=Image.fromarray(rgb),text='. '.join(prompts)+'.',return_tensors='pt').to('cuda')
        r=model(**ins)
        return (r.logits[0].sigmoid().cpu().numpy(),r.pred_boxes[0].cpu().numpy(),processor.tokenizer.convert_ids_to_tokens(ins.input_ids[0]))
from rpc import serve
serve(sys.argv[1],run)
