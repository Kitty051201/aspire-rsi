from protocol import *
def initialize(c):
 e,o=make(c);d=e.native.env;sim=d.sim;m=sim.model
 x=next(x for x in d.parsed_problem['initial_state'] if 'top_side' in x[-1])
 info=dict(warmup=5,settling_steps=0,repairs=[])
 if not d._eval_predicate(x):
  obj=d.get_object(x[1]);j=obj.joints[0]
  q=sim.data.get_joint_qpos(j).copy()
  q[3:]=e.initial_orientation[x[1]];sim.data.set_joint_qpos(j,q);sim.forward()
  site=sim.data.get_site_xpos(x[-1])
  def bottom(n):
   i=m.geom_name2id(n);r=sim.data.geom_xmat[i].reshape(3,3)[2]
   a=m._model.geom_aabb[i]
   return sim.data.geom_xpos[i,2]+r@a[:3]-abs(r)@a[3:]
  delta=site-q[:3]
  delta[2]=site[2]+.002-min(map(bottom,obj.contact_geoms))
  q[:3]+=delta
  sim.data.set_joint_qpos(j,q);sim.data.set_joint_qvel(j,np.zeros(6));sim.forward()
  info['repairs'].append(dict(predicate=x,translation=delta.tolist(),reason='missing support',rule='center on support site restoring pre-warmup sampled orientation'))
 for k in range(12):
  o=e.step(np.array([0.]*6+[-1.]))[0]
  info['settling_steps']+=1
 info['support']=bool(d._eval_predicate(x))
 info['goal_initial']=bool(e.native.check_success())
 info['initial_contact']=any(z['violated'] for z in evaluate_all_constraints(d))
 info['layout']=digest(sim.data.qpos)
 info["placement_fingerprints"]={k:digest(sim.data.get_joint_qpos(obj.joints[0])[:2].round(4)) for k,obj in d.objects_dict.items() if obj.joints}
 info['light']=digest(m.light_diffuse);info['texture']=digest(m.tex_data)
 info['camera']=[digest(sim.data.cam_xpos),digest(sim.data.cam_xmat)]
 info['noise']=[digest(noisy(c,o,cam,0)) for cam in ('agentview','robot0_eye_in_hand')]
 info['speeds']={k:round(float(np.linalg.norm(sim.data.get_joint_qvel(d.get_object(k).joints[0])[:3])),5) for k in d.objects_dict if d.get_object(k).joints}
 info['valid']=bool(info['support'] and not info['goal_initial'] and not info['initial_contact'] and max(info['speeds'].values())<.08)
 return e,o,info
if __name__=='__main__':
 c=json.load(open('multi4.json'))[int(sys.argv[1])]
 e,o,info=initialize(c)
 print(json.dumps(info))
 e.close()
