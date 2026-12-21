from samples import *
d=pd.read_csv('scores.csv',dtype={'smoke_gt':str})
pd.testing.assert_frame_equal(d[gt.columns],gt)
assert len(d)==35566
rows=[]
for group,g in d.groupby('group'):
 pos=g.smoke_gt.values=='1'
 neg=g.smoke_gt.values=='0'
 first=g.frame_id.values==1
 print(group,len(g),pos.sum(),neg.sum())
 def record(name,area,send):
  r=dict(group=group,method=name,area_pct=area,positive=sum(send&pos),negative=sum(send&neg),total=sum(send))
  for v,s in onsets.items():
   ids=np.where(g.video_id.values==v)[0]
   if not len(ids):continue
   j=ids[s-1]
   assert pos[j] and not pos[ids[:s-1]].any()
   q=send[j:ids[-1]+1][:np.cumprod(pos[j:ids[-1]+1]).sum()]
   f=round(g.fps.iloc[j])
   r[v]=np.argmax(q) if q.any() else -1
   r[v+'_5s']=sum(q[:5*f])
  rows.append(r)
 basekeep=first|(g.sum5_12.values*100000>=28*g.pixels.values)
 record('gray',.028,basekeep)
 for name in [k for k in d if k.startswith(('up','abs'))]:
  a=g[name].values*100/g.pixels.values
  for mode in ('fixed','recall','budget','extra'):
   if mode=='fixed': t=.028
   elif mode=='recall':t=np.sort(a[pos&~first])[-sum(basekeep&pos&~first)]
   else:
    n=sum(basekeep&neg&~first) if mode=='budget' else int(sum(neg)*.02)
    t=np.nextafter(np.sort(a[neg&~first])[-n-1],np.inf)
   keep=first|(a>=t)
   if mode=='extra':keep|=basekeep
   record(name+'_'+mode,t,keep)
r=pd.DataFrame(rows)
r.to_csv('results.csv',index=False)
print(r[(r.group!='lapse4')&(~r.method.str.contains('fixed'))].dropna(axis=1,how='all').to_string(index=False))
