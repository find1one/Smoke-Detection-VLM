exec(open('flow_audit.py',encoding='utf-8-sig').read().split('for v in')[0])
for v in ['fire23','fire28']:
 d={int(x['frame_id']) for x in rows if x['video_id']==v and x['first']=='0'}
 cap=r.capture(r.source(r.VIDEOS,v));z=[]
 for i in range(1,max(d)+1):
  cap.grab()
  if i not in d and i+1 not in d:continue
  g=r.prepare(cap.retrieve()[1])
  if i in d:
   p=c.matchTemplate(g,prev[20:-20,20:-20],c.TM_CCOEFF_NORMED)
   _,score,_,(x,y)=c.minMaxLoc(p)
   z.append([i,x-20,y-20,score])
  prev=g
 a=np.array(z);print(v,len(z),sum(np.max(abs(a[:,1:3]),axis=1)>0),np.median(a[:,3]))
 np.savetxt(v+'_shift.csv',a,delimiter=',',header='frame,dx,dy,score',comments='',fmt='%.5f')
