from host import *
def verify(e):
 d=e.native.env;s=d.sim;m=s.model
 def check():return [[v['native_violated'],v['violated']] for v in sb.evaluate_all_constraints(d)]
 out={'separated':check()}
 assert not any(map(any,out['separated']))
 ids=[g for g in range(m.ngeom) if m.geom_group[g]==0 and any(n in (m.geom_id2name(g) or '') for n in ['robot','gripper'])]
 out['robot']=[m.geom_id2name(g) for g in ids]
 print(out)
 def geoms(n):return [m.geom_name2id(a) for a in d.get_object(n).contact_geoms]
 beer='bottle_of_beer__7_1';book='black_book_1';box='white_place_box_1'
 def joint(n):return d.get_object(n).joints[0]
 def inject(n,g):
  j=joint(n);q=s.data.get_joint_qpos(j).copy()
  q[:3]+=s.data.geom_xpos[g]-s.data.geom_xpos[geoms(n)[0]]
  s.data.set_joint_qpos(j,q);s.forward()
 save=s.get_state()
 for n,g,k in [(book,geoms(beer)[0],1),(book,geoms(box)[0],2),(beer,ids[-1],0),(beer,ids[2],0)]:
  inject(n,g);c=check();print(n,g,c);out[str(k)+'_'+str(g)]=c
  assert c[k][1]
  s.set_state(save);s.forward()
 original=s.step;count=0
 def pulse():
  nonlocal count
  count+=1
  if count==2:s.set_state(save);s.forward()
  original()
  if count==1:inject(beer,ids[-1])
 s.step=pulse
 e.install_contact_monitor();e.recording=True
 e.step(neutral)
 out['pulse']=[count,e.first_substep,e.violated,check()]
 assert e.first_substep==1 and e.violated and not any(map(any,check()))
 return out
if __name__=='__main__':
 rec=[]
 diff={}
 for k,i in enumerate([0,0,1]):
  e,o,fp,init=setup(i)
  try:
   x=obs(e,o,i,0);s=e.native.env.sim
   fp.update({n:h(np.asarray(v).tobytes()) for n,v in x.items()})
   fp['appearance']=h(s.model.light_diffuse.tobytes()+s.model.tex_data.tobytes())
   print(k,init,fp['rgb0'],x['tcp'],x['q'])
   if k==0:ref=x
   if k==1:
    for n in ["rgb0","rgb1"]:
     delta=np.abs(x[n].astype(float)-ref[n]);print("diff",n,delta.max(),delta.mean(),(delta>0).sum())
     diff[n]=[int(delta.max()),int((delta>0).sum())];assert delta.max()<=1 and (delta>0).sum()<500
   rec.append(fp)
   if k==0:
    np.savez('compat.npz',**x);Image.fromarray(x['rgb0']).save('compat.jpg')
    proof=verify(e);print(proof['pulse'])
  finally:e.close()
 print({n:(rec[0][n][:10],rec[1][n][:10],rec[2][n][:10]) for n in rec[0]})
 assert all(rec[0][n]==rec[1][n] for n in rec[0] if not n.startswith('rgb')) and all(rec[0][n]!=rec[2][n] for n in ['layout','appearance','T0','rgb0'])
 Path('validation.json').write_text(json.dumps(dict(fingerprints=rec,contact=proof,rgb_max_and_count=diff),indent=2))
