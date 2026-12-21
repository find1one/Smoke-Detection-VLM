import sys,csv,cv2 as c,numpy as np
sys.path.insert(0,'..')
import run_dense as r
c.setNumThreads(3)
engine=c.FarnebackOpticalFlow_create(*r.FLOW_ARGS)
rows=list(csv.DictReader(open('flow_nosmoke_frames.csv',encoding='utf-8-sig')))
for v in ['fire28','fire20','fire23']:
 d={int(x['frame_id']):int(x['flow_px']) for x in rows if x['video_id']==v and x['first']=='0'}
 cap=r.capture(r.source(r.VIDEOS,v))
 shots=[]; data=[]
 sel=set(np.array_split(list(d),12)[i][len(a)//2] for i,a in enumerate(np.array_split(list(d),12)))
 for i in range(1,max(d)+1):
  ok,f=cap.read()
  if i not in d and i+1 not in d:continue
  g=r.prepare(f)
  if i in d:
   m=r.peak(r.displacement(engine,g,prev,False))[1]
   _,l,s,_=c.connectedComponentsWithStats(m)
   k=1+s[1:,4].argmax()
   x,y,w,h,n=s[k]; t=g.size*.0005
   data.append([i,x,y,w,h,n,d[i],sum(s[1:,4]>=t),np.mean(c.absdiff(g,prev)[l==k])])
   if i in sel:
    a=f.copy();a[m>0]=(0,220,255);a[l==k]=(0,0,255)
    b=c.addWeighted(f,.48,a,.52,0)
    c.rectangle(b,(x,y),(x+w-1,y+h-1),(0,0,255),2)
    b=c.resize(b,(320,240));c.putText(b,str(i),(12,228),0,.65,(0,255,0),2)
    shots.append(b)
  prev=g
 cap.release()
 np.savetxt(v+'_audit.csv',data,delimiter=',',fmt='%.4f',header='frame,x,y,w,h,area,original,regions,mean_difference',comments='')
 c.imwrite(v+'_audit.jpg',np.vstack([np.hstack(shots[j:j+3]) for j in range(0,12,3)]))
 print(v,len(data),flush=True)
