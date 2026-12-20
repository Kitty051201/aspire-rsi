import numpy as np
from scipy.spatial.transform import Rotation
def unproject(x,z):
 v,u=np.indices(z.shape)
 return (np.stack((u+.5,v+.5,np.ones_like(v)),2)@np.linalg.inv(x['K']).T*z[:,:,None])@Rotation.from_quat(np.roll(x['quat'],-1)).as_matrix().T+x['pos']
def fk(path):
 M=np.tile(np.eye(4),(len(path),1,1))
 for q,a,d,alpha in zip(path.T,[0,0,0,.0825,-.0825,0,.088],[.333,0,.316,0,.384,0,0],[0,-1,1,1,-1,1,1]):
  A=np.eye(4);A[:3,:3]=Rotation.from_euler('x',alpha*np.pi/2).as_matrix();A[0,3]=a
  B=np.tile(np.eye(4),(len(path),1,1));B[:,:3,:3]=Rotation.from_euler('z',q[:,None]).as_matrix();B[:,2,3]=d
  M=M@A@B
 return M[:,:3,3]+.204*M[:,:3,2],M[:,:3,2]
