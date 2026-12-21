exec(open('flow_audit.py',encoding='utf-8-sig').read().split('for v in')[0])
for v in ['fire28','fire23','fire20']:
 d={int(x['frame_id']):int(x['flow_px']) for x in rows if x['video_id']==v and x['first']=='0'}
 cap=r.capture(r.source(r.VIDEOS,v))
 data=[]
 for i in range(1,max(d)+1):
  ok,f=cap.read()
  if i not in d and i+1 not in d:continue
  g=r.prepare(f)
  if i in d:
   m=r.peak(r.displacement(engine,g,prev,False))[1]
   h,w=g.shape; a,b=round(.05*h),round(.05*w)
   s=c.connectedComponentsWithStats(m[a:-a,b:-b])[2][1:,4]
   data.append([i,max(s,default=0),int(max(s,default=0)>=g.size*.0005)])
  prev=g
 cap.release()
 np.savetxt(v+'_inner.csv',data,delimiter=',',fmt='%d',header='frame,inner_area,keep',comments='')
 print(v,np.sum(data,axis=0),flush=True)
