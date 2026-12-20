import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
def groups(a,r=.012):
    if not len(a):return []
    tree=cKDTree(a)
    _,l=connected_components(tree.sparse_distance_matrix(tree,r,output_type='coo_matrix'))
    return [a[l==idx] for idx in np.argsort(-np.bincount(l)) if np.sum(l==idx)>25]
def planar(xyz,dep):
    x=xyz[(dep>0)&(np.linalg.norm(xyz,axis=2)<1.05)&(xyz[:,:,0]>.1)]
    counts,bins=np.histogram(x[:,2],bins=240,range=(-.4,.8))
    i=counts.argmax()
    floor=np.median(x[(x[:,2]>=bins[i])&(x[:,2]<bins[i+1]),2])
    return floor,groups(x[(x[:,2]>floor+.012)&(x[:,2]<floor+.5)])
