from host import *
def observe(e,o,c,t):
 m=e.native.env.sim
 base=m.data.get_body_xpos('robot0_link0').copy()
 A=[]
 for i,key in enumerate(['agentview','robot0_eye_in_hand']):
  X=get_camera_extrinsic_matrix(m,key);X[:3,3]-=base
  A.append((noisy(c,o[key+'_image'],t,i)[::-1].copy(),get_real_depth_map(m,o[key+'_depth'][::-1,:,0]).copy(),get_camera_intrinsic_matrix(m,key,N,N),X))
 return A,o['robot0_joint_pos'].copy(),o['robot0_eef_pos']-base,o['robot0_eef_quat'].copy(),o['robot0_gripper_qpos'].copy()
if __name__=='__main__':
 import pickle
 c=json.load(open('config.json'))[0];e,o=start(c)
 obs=observe(e,o,c,0)
 pickle.dump(obs,open('sample','wb'));print(obs[1:]);e.close()
