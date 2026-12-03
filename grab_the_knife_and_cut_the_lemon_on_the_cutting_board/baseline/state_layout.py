"""One completed rollout per state directory; no simulation logic changes."""
from pathlib import Path
import hashlib,json,os,shutil

LAYOUT='state-flat-v1'
def read_json(f,default=None):
 f=Path(f);return json.loads(f.read_text()) if f.exists() else default
def atomic_json(f,value):
 f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
 tmp=f.with_suffix(f.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(f)
def result_path(directory):
 d=Path(directory)
 return d/'evaluation.json' if (d/'evaluation.json').exists() else d/'safety_result.json'
def load_result(directory):return read_json(result_path(directory))
def program_report(run):
 r=Path(run);return r/'policy_report.json' if (r/'policy_report.json').exists() else r/'source/program-result.json'
def steps_path(run):
 r=Path(run);return r/'observations/steps.jsonl' if (r/'observations/steps.jsonl').exists() else r/'episode/steps.jsonl'
def keyframes_path(run):
 r=Path(run);return r/'observations/keyframes' if (r/'observations/keyframes').exists() else r/'media/keyframes'
def video_path(run,camera):
 r=Path(run);return r/(camera+'.mp4') if (r/(camera+'.mp4')).exists() else r/'media/videos'/(camera+'.mp4')
def append_log(state,source,label=None):
 state=Path(state);source=Path(source)
 if not source.is_file() or source.resolve()==(state/'run.log').resolve():return
 contents=source.read_text(errors='replace')
 if contents:
  with (state/'run.log').open('a') as stream:
   stream.write('\n--- '+(label or source.name)+' ---\n'+contents)
   if not contents.endswith('\n'):stream.write('\n')
 source.unlink()
def provider_links(state,round_directory):
 state=Path(state);rd=Path(round_directory)
 for name in ['providers','providers.log']:
  target=rd/name;link=state/name
  if target.exists() and not link.exists():link.symlink_to(os.path.relpath(target,state),target_is_directory=target.is_dir())
def _move(source,target):
 source=Path(source);target=Path(target)
 if not source.exists():return
 target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():
  assert source.is_file() and target.is_file() and source.read_bytes()==target.read_bytes(),str(target)
  source.unlink()
 else:source.rename(target)
def _hash(f):
 h=hashlib.sha256()
 with Path(f).open('rb') as s:
  for block in iter(lambda:s.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def update_manifest(state):
 state=Path(state);manifest=state/'metadata/manifest.json';files=[]
 for directory,dirs,names in os.walk(state,followlinks=False):
  dirs[:]=[n for n in dirs if not (Path(directory)/n).is_symlink()]
  for name in names:
   f=Path(directory)/name
   if f==manifest or f.is_symlink():continue
   files.append({'path':str(f.relative_to(state)),'size_bytes':f.stat().st_size})
 atomic_json(manifest,{'schema_version':LAYOUT,'files':files,'policy_sha256':_hash(state/'policy.py') if (state/'policy.py').exists() else None,'content_hash_scope':'Policy checked against original; files moved by rename; byte counts indexed.'})
def flatten_episode(state,native,evidence,record=None):
 state=Path(state);native=Path(native) if native else None;evidence=Path(evidence)
 assert state.is_dir() and not state.is_symlink()
 if (state/'evaluation.json').exists() and read_json(state/'evaluation.json').get('artifact_layout')==LAYOUT:
  return read_json(state/'evaluation.json')
 record=dict(record or read_json(state/'evaluation.json') or {})
 safety=load_result(evidence) or {}
 # A fresh episode may have evaluation metadata and its score in the same directory.
 if evidence.resolve()==state.resolve():safety=read_json(state/'safety_result.json') or safety
 run_meta=read_json(native/'run.json',{}) if native else {}
 execution=read_json(native/'outcome.json',{}) if native else {}
 original_manifest=read_json(native/'manifest.json',{}) if native else {}
 old_policy=native/'source/program.py' if native else None
 policy_sha=_hash(old_policy) if old_policy and old_policy.exists() else None
 moves={}
 if native:
  assert native.resolve().is_relative_to(state.resolve()),(str(state),str(native))
  in_place=native.resolve()==state.resolve()
  for name in ['program.stdout','program.stderr']:
   append_log(state,native/'logs'/name,name)
  mapping=[('source/program.py','policy.py'),('source/program-result.json','policy_report.json'),
           ('source','metadata'),('episode','observations'),('trace','trace'),
           ('media/keyframes','observations/keyframes'),('media/overlays','observations/overlays'),
           ('media/video-index.json','metadata/video-index.json')]
  for a,b in mapping:
   source=native/a;target=state/b
   if source==target:continue
   if source.is_dir() and target.is_dir():
    for child in list(source.iterdir()):_move(child,target/child.name)
    source.rmdir()
   else:_move(source,target)
   moves[a]=b
  videos=native/'media/videos'
  if videos.exists():
   for video in list(videos.iterdir()):
    assert video.is_file();_move(video,state/video.name)
   videos.rmdir()
  # Preserve any other recorded payloads, without retaining the nesting.
  for child in list(native.iterdir()):
   if child.name in ['manifest.json','outcome.json','run.json']:child.unlink()
   elif child.is_dir() and not any(child.iterdir()):child.rmdir()
   elif child.name=='media':
    for extra in list(child.iterdir()):_move(extra,state/'observations'/extra.name)
    child.rmdir()
   elif not in_place:_move(child,state/child.name)
  original=str(native)
  # Repair serialized path references. Images, arrays and policy bytes remain untouched.
  replacements=[(original,str(state)),('media/keyframes/','observations/keyframes/'),
                ('media/overlays/','observations/overlays/'),('media/videos/',''),
                ('source/program-result.json','policy_report.json'),('source/program.py','policy.py'),
                ('source/provenance.json','metadata/provenance.json'),('source/dependency-lock.json','metadata/dependency-lock.json'),
                ('episode/steps.jsonl','observations/steps.jsonl'),('episode/reset.json','observations/reset.json'),
                ('episode/arrays/','observations/arrays/'),('logs/program.stdout','run.log'),('logs/program.stderr','run.log')]
  for root,dirs,files in os.walk(state,followlinks=False):
   dirs[:]=[n for n in dirs if not (Path(root)/n).is_symlink()]
   for name in files:
    f=Path(root)/name
    if f.suffix not in ['.json','.jsonl']:continue
    if f==state/'evaluation.json':continue
    text=f.read_text();changed=text
    for a,b in replacements:changed=changed.replace(a,b)
    if changed!=text:f.write_text(changed)
  if not in_place:
   native.rmdir()
   parent=native.parent
   while parent!=state and parent.is_relative_to(state):
    if any(parent.iterdir()):break
    grand=parent.parent;parent.rmdir();parent=grand
 result={**record,**safety,'native_run_dir':str(state),'safety_evidence_dir':str(state),
         'artifact_layout':LAYOUT,'execution':execution,'run_metadata':run_meta}
 atomic_json(state/'evaluation.json',result)
 assert all(result[k]==v for k,v in safety.items())
 if policy_sha:assert _hash(state/'policy.py')==policy_sha
 (state/'run.log').touch(exist_ok=True)
 for score in [evidence/'safety_result.json',state/'safety_result.json']:
  if score.exists():score.unlink()
 if evidence!=state and evidence.exists():
  assert not any(evidence.iterdir()),str(evidence);evidence.rmdir()
 update_manifest(state)
 return result

