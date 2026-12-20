from host import *
from score import *
from types import SimpleNamespace as ns
e,o,info=reset(json.load(open('draft/cases.json'))[0])
d=e.native.env;orig=d.sim
try:
 raw,=d.parsed_problem['goal_state'];fixed=fixed_predicate(d)
 obj=d.get_object(raw[1])
 names=[s for s in obj.contact_geoms if str(b.extract_trailing_int(s)) in fixed[2]]
 other=[s for s in obj.contact_geoms if s not in names]
 assert len(names)==14 and {str(b.extract_trailing_int(x)) for x in names}==set(fixed[2])
 pads=[orig.model.geom_name2id('gripper0_finger%d_pad_collision'%i) for i in [1,2]]
 count=0;native=0
 for s in names+other[:1]:
  for subset in [[],pads[:1],pads[1:],pads]:
   fake=[ns(geom1=pad,geom2=orig.model.geom_name2id(s)) for pad in subset]
   d.sim=ns(model=orig.model,data=ns(ncon=len(fake),contact=fake))
   assert fixed_goal(e)==(len(fake)==2 and s in names)
   count+=fixed_goal(e);native+=int(d._eval_predicate(raw))
 assert count==14 and native==1
 print('PASS',native,count,'each side alone fails; excluded part fails')
finally:d.sim=orig;e.close()
