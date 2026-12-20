from vision import *
def cloud(z,T,f):
 y,x=np.indices(z.shape);h,w=z.shape
 return np.stack([(x-(w-1)/2)*z/f,(y-(h-1)/2)*z/f,z],axis=2)@T[:3,:3].T+T[:3,3]
if __name__=='__main__':
 a=dict(np.load('input.npz'));D=rpc('depth',**a);z=D['depth'];p=cloud(z,a['T'],a['f'])
 b,m=segment(a['rgb'])
 print('filter',D['robot'].sum(),D['valid'].sum(),(z>0).sum())
 for k,g in m.items():
  if not g:continue
  mask=g[0][0];x=p[mask&(z>0)]
  print(k,mask.sum(),len(x),np.round(np.percentile(x,[1,50,99],axis=0),4))
  if k in ['desk organizer','book']:
   u,n=np.unique(np.round(x[:,2]*1000),return_counts=True);print('height',sorted(zip(n,u),reverse=True)[:8])
   top=x[x[:,2]>np.percentile(x[:,2],98)-.004]
   print('top',len(top),np.round(np.percentile(top,[0,50,100],axis=0),4))
   if k=='desk organizer':
    for h in range(2):
     u,n=np.unique(np.round(top[:,h]*200),return_counts=True);print('peaks',sorted(zip(n,u),reverse=True)[:12])
 u,n=np.unique(np.round(p[z>0][:,2]*1000),return_counts=True);print(sorted(zip(n,u),reverse=True)[:8])
