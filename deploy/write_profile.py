import json,pathlib,sys
root=pathlib.Path('/data20t/embodied/why/aspire/ASPIRE')
profile=json.loads((root/'configs/profiles/rtx4090.json').read_text())
profile['name']='why-rtx4090'
profile['description']='ASPIRE local providers on the explicitly selected GPU'
profile['gpus']={name:int(sys.argv[1]) for name in profile['gpus']}
(root/'configs/profiles/why-rtx4090.json').write_text(json.dumps(profile,indent=2))
