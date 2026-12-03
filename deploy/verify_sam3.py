"""Validate the existing checkpoint with ASPIRE's pinned SAM3 implementation."""
import json,os,pathlib,time
import numpy as np
from PIL import Image,ImageDraw
import torch
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

ROOT=pathlib.Path('/data20t/embodied/why/aspire');path=ROOT/'deploy/sam3_compatibility.json'
report=json.loads(path.read_text());report['stage']='ASPIRE_pinned_loader';report['started']=time.time()
path.write_text(json.dumps(report,indent=2))
try:
    torch.set_num_threads(8)
    model=build_sam3_image_model(device='cpu',load_from_HF=False,enable_inst_interactivity=True)
    raw=torch.load(report['source'],map_location='cpu',weights_only=True,mmap=True)
    if isinstance(raw.get('model'),dict):raw=raw['model']
    state={key.replace('detector.',''):value for key,value in raw.items() if 'detector' in key}
    state.update({key.replace('tracker.','inst_interactive_predictor.model.'):value for key,value in raw.items() if 'tracker' in key})
    incompatible=model.load_state_dict(state,strict=False)
    report['missing_keys']=list(incompatible.missing_keys)
    report['unexpected_keys']=list(incompatible.unexpected_keys)
    report['matched_parameter_keys']=len(model.state_dict())-len(incompatible.missing_keys)
    if incompatible.missing_keys:raise RuntimeError('Checkpoint does not populate the pinned SAM3 model')
    report['compatible_load_tested']=True
    report['loader_cpu_pass']=True
    path.write_text(json.dumps(report,indent=2))
    image=Image.new('RGB',(256,256),(230,230,230));draw=ImageDraw.Draw(image)
    draw.rectangle((80,55,175,210),fill=(220,30,30));image.save(ROOT/'deploy/sam3_probe_input.png')
    if torch.cuda.is_available():
        model=model.to('cuda');processor=Sam3Processor(model,device='cuda',confidence_threshold=0.0)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            image_state=processor.set_image(image)
            output=processor.set_text_prompt(state=image_state,prompt='red object')
        torch.cuda.synchronize()
        report['gpu_forward_pass']=True
        report['gpu_name']=torch.cuda.get_device_name(0)
        report['synthetic_probe_results']=int(len(output.get('scores',[])))
        report['synthetic_probe_note']='Kernel/interface check only; not a segmentation-accuracy benchmark.'
    else:
        report['gpu_forward_pass']=False
        report['gpu_error']='CUDA unavailable'
    report['stage']='complete';report['ended']=time.time()
except Exception as exc:
    report['stage']='failed';report['error']=repr(exc)
    path.write_text(json.dumps(report,indent=2));raise
path.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
