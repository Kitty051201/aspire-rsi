import random,hashlib
from pathlib import Path
def extend(c,meta):
 r=random.Random(c['seed']*17)
 names=r.sample(['butter','milk','orange_juice','macaroni_and_cheese'],r.choice([2,3]))
 spots=[(.27,-.10),(-.17,.18),(-.16,-.30)]
 r.shuffle(spots)
 text=meta.bddl_path.read_text()
 for name,(x,y) in zip(names,spots):
  text=text.replace('(:regions','(:regions\n ('+name+'_added (:target floor) (:ranges (('+f'{x-.025} {y-.035} {x+.025} {y+.035}'+'))) (:yaw_rotation ((0.0 0.0))))')
  text=text.replace('(:objects','(:objects\n '+name+'_1 - '+name)
  text=text.replace('(:init','(:init\n (On '+name+'_1 floor_'+name+'_added)')
 return text,dict(version='multi-v4',sampler='official BDDL center ranges, ensure_object_boundary_in_range=False',added=names,regions=spots[:len(names)],sha256=hashlib.sha256(text.encode()).hexdigest())
def taskfile(c,meta):
 text,env=extend(c,meta)
 assert env==c['environment'] or str(env['sha256'])==c['environment']['sha256']
 path=Path('multi-v4')/(env['sha256']+'.bddl')
 assert path.read_text()==text
 return str(path.resolve())
