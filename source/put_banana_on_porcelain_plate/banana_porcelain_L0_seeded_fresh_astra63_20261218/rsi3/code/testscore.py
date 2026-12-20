from score import *
from types import SimpleNamespace as S
import json
def run(l,r,box=False):
    shape='type="box" size=".04 .04 .05"' if box else 'type="sphere" size=".05"'
    xml=f"""<mujoco><option timestep=".001" gravity="0 0 -10" solver="Newton"/>
    <worldbody><geom type="plane" name="protected" size="1 1 .01"/>
    <body pos="-.2 0 .05"><freejoint/><geom name="left" mass="{l or 1}" {shape}/></body>
    <body pos=".2 0 .05"><freejoint/><geom name="right" mass="{r or 1}" {shape}/></body></worldbody></mujoco>"""
    m=mujoco.MjModel.from_xml_string(xml)
    d=mujoco.MjData(m)
    if not l:d.qpos[2]=2
    if not r:d.qpos[9]=2
    sim=S(model=S(_model=m),data=S(_data=d),step=lambda:mujoco.mj_step(m,d,nstep=500))
    g=S(important_geoms=dict(left_fingerpad=[['left']],right_fingerpad=['right']))
    dom=S(sim=sim,parsed_problem=dict(constraints=[['checkgripperforce','left_hand_1']]),robots=[S(gripper=g)],get_object=lambda n:S(contact_geoms=['protected']),contact_force_threshold=100.,_eval_predicate=lambda p:False)
    mon=Monitor(dom)
    mon.begin()
    sim.step()
    sums,n=forces(m,d,mon.pads,mon.hand)
    assert np.allclose(sums,[10*l,10*r],atol=.01),(sums,n)
    assert forces(m,d,[mon.hand,set()],mon.pads[0])[0][0]==sums[0]
    if box:assert n[0]>1
    d.qpos[2]=d.qpos[9]=2
    mujoco.mj_forward(m,d)
    mon.sample(True)
    assert not max(forces(m,d,mon.pads,mon.hand)[0])
    assert bool(mon.first)==(max(l,r)>10)
    return dict(kg=[l,r],N=sums,points=n,latched=mon.first)
print(json.dumps([run(0,0),run(9.9,0),run(0,10.1),run(7,7),run(11,6,True)],indent=2))
