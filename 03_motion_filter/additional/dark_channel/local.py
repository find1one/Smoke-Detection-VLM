from samples import *
boxes=[(8,62,42),(147,73,110),(104,104,135),(159,85,190),(140,84,175)]
rows=[]
board=[]
for (v,s),(x,y,z) in zip(onsets.items(),boxes):
 g=gt[gt.video_id==v]
 f=round(g.fps.iloc[0])
 cap=base.capture(base.source(base.VIDEOS,v))
 line=[]
 for i in range(1,s+5*f):
  ok,a=cap.read()
  if i<s-5*f:continue
  h,w=a.shape[:2]
  def box(u):return (round((u-7)*w/320),round((y-7)*h/180),round((u+7)*w/320),round((y+7)*h/180))
  def measure(u):
   l,t,r,b=box(u)
   return dark(a[max(0,t-7):b+7,max(0,l-7):r+7],15)[7:7+b-t,min(l,7):min(l,7)+r-l].mean()
  rows.append([v,i,(i-s)/f,g.iloc[i-1].smoke_gt,measure(x),measure(z)])
  if i in [max(1,s-5*f),s,s+f-1,s+5*f-1]:
   for u,color in [(x,(0,200,255)),(z,(255,180,0))]:
    l,t,r,b=box(u)
    c.rectangle(a,(l,t),(r,b),color,max(1,w//500))
   line.append(c.resize(a,(384,216)))
 board.append(np.hstack(line))
 cap.release()
c.imwrite('regions.jpg',np.vstack(board))
d=pd.DataFrame(rows,columns=['video','frame','sec','gt','source','control'])
d.to_csv('local.csv',index=False)
for v,g in d.groupby('video'):
 pre=g[g['gt']=='0']
 print(v,len(pre),pre.source.std().round(2),[(a.source.mean().round(2),a.control.mean().round(2)) for a in [pre,g[(g.sec>=0)&(g.sec<1)],g[g.sec>=0],g[g.sec>=4]]])
