import os,sys,hashlib,json,subprocess,shutil,pathlib
P=pathlib.Path
folder=P(sys.argv[1]);folder.mkdir()
paths=['host.py','smoke.py','worker.py','client.py','depth.py','run.py','policy.py','cases.json','launch.sh']
for p in paths:shutil.copy(p,folder/p)
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
versions={}
for n,p in zip(['env','cu','sam','dino'],[os.environ['VIRTUAL_ENV'],os.environ['ASPIRE_REPO']+'/.venv-curobo',os.environ['ASPIRE_REPO']+'/.venv-sam3','/data20t/embodied/share/inter-nav/envs/CapNav']):
 versions[n]=subprocess.check_output([p+'/bin/python','-c','import sys,importlib.metadata as m; print(sys.version);print({x.metadata["Name"]:x.version for x in m.distributions() if (x.metadata["Name"] or "").lower() in "torch torchvision transformers numpy scipy mujoco warp-lang sam3 curobo pillow imageio-ffmpeg".split()})']).decode()
a,b,c=[json.load(open(x+'.json')) for x in 'abc']
assert a==b and a['layout']!=c['layout']
config=dict(versions=versions,code={p:sha(p) for p in paths},framework='fa00f0ef2bc1d91d594b9aa502c22133c9f538f7',libero='19ec8df23eedfbb9265bafd3e56495fcebfcfcd0',curobo='a35a708ecfbb26eb9ab2d7ef22c65919c4fae4a9',sam3='6fe87d64a5beb9084923d7a9e002741178635b09',sam3_sha256='9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e',dino='IDEA-Research/grounding-dino-base 12bdfa3120f3e7ec7b434d90674b3396eccf88eb',rng='policy seed 0, tf32 off, cudnn benchmark off; GPU parallel reductions not guaranteed bitwise',filter='FilterDepth .03-3m flying .25 no smoothing + opposing coherent neighbors 4mm, thin test 686/690, spike rejected. RobotSegmenter 12mm, ASPIRE voxel mesh 9mm',repeat='case 0 identical twice, case 1 varies layout camera light RGB depth',goal='On: stove bowl in contact with plate and bowl center no lower than plate. No release test.',safety='contactfix-v2: controlled link6 and finger2 pad contact native false repaired true, first substep latched. Bowl vs protected bottle with hand both true. Separation all false.')
(folder/'config.json').write_text(json.dumps(config,indent=2))
