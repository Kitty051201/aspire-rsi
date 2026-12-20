import cv2,numpy as np
def render(out,events,writer):
 v=writer('planning.mp4',640);m=np.load(out/'observed_map.npz')
 xy=lambda p:np.int32(np.stack((p[...,1]*470+320,570-p[...,0]*465-p[...,2]*290),-1)).clip(0,639)
 try:
  for e in events:
   if e['event'] not in ['candidate','accepted','rejected']:continue
   im=np.zeros((640,640,3),np.uint8)
   for k,c in [('cloud',(89,165,176)),('excluded',(245,157,60))]:
    x,y=xy(m[k]).T;im[y,x]=c
   if e['phase']=='pre':
    x,y=xy(m['excluded']).T;im[y,x]=(89,165,176)
   if 'route' in e:cv2.polylines(im,[xy(e['route'])],False,(90,240,90) if e['event']=='accepted' else (245,224,90),3)
   cv2.circle(im,xy(e['target']),6,(245,125,147),2)
   for i,s in enumerate([f"t={e['t']} {e['event']} {e['phase']}  map cached t={m['cached']}",'teal: scene   orange: contact exclusion','pink: TCP goal    TCP exclusion: none']):
    cv2.putText(im,s,(12,25+i*24),0,.55,(255,255,255),1,cv2.LINE_AA)
   for j in range(20):v.send(im)
 finally:v.close()
