from run import *
boxes=[(8,62,42),(147,73,110),(104,104,135),(159,85,190),(140,84,175)]
rows=[]
for (v,s),(x,y,z) in zip(onsets.items(),boxes):
 g=gt[gt.video_id==v]
 f=round(g.fps.iloc[0])
 cap=base.capture(base.source(base.VIDEOS,v))
 for i in range(1,s+5*f):
  ok,a=cap.read()
  if i<s-5*f:continue
  h,w=a.shape[:2]
  def measure(u):
   l,t,r,b=round((u-7)*w/320),round((y-7)*h/180),round((u+7)*w/320),round((y+7)*h/180)
   start=max(0,l-5)
   X=c.cvtColor(a[t-5:b+5,start:r+5],c.COLOR_BGR2GRAY).astype('float32')
   def avg(m):return c.blur(m,(8,8))[5:5+b-t,l-start:r-start]
   return np.sqrt(np.maximum(avg(X*X)-avg(X)**2,0)).mean(),avg(np.abs(c.Laplacian(X,c.CV_32F))).mean()
  rows.append([v,i,(i-s)/f,g.iloc[i-1].smoke_gt,*measure(x),*measure(z)])
 cap.release()
d=pd.DataFrame(rows,columns=['video','frame','sec','gt','contrast','detail','contrast_bg','detail_bg'])
d.to_csv('local.csv',index=False)
old=pd.read_csv('../dark_channel/local.csv',dtype={'gt':str})
pd.testing.assert_frame_equal(d.iloc[:,:4],old.iloc[:,:4])
out=[]
for v,g in d.groupby('video'):
 for k in ['contrast','detail']:
  pre=g[g['gt']=='0']
  for n in (1,5):
   post=g[(g.sec>=0)&(g.sec<n)]
   assert (post['gt']=='1').all()
   def pct(key):return (post[key].mean()/pre[key].mean()-1)*100
   out.append(dict(video=v,feature=k,n=n,pre=len(pre),mean=pre[k].mean(),sd=pre[k].std(),change=pct(k),bg=pct(k+'_bg'),delta_sd=(post[k].mean()-pre[k].mean())/pre[k].std(),below10=(post[k]<pre[k].quantile(.1)).mean()))
r=pd.DataFrame(out)
r.to_csv('changes.csv',index=False)
print(r.round(2).to_string(index=False))
