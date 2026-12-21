from run import *
rows=[]
for path,direction in [('scores.csv','down'),('up.csv','up')]:
 d=pd.read_csv(path,dtype={'smoke_gt':str})
 pd.testing.assert_frame_equal(d[gt.columns],(gt if direction=='down' else gt[gt.group=='other7'].reset_index(drop=True)))
 for group,g in d.groupby('group'):
  pos=g.smoke_gt.values=='1'
  neg=g.smoke_gt.values=='0'
  first=g.frame_id.values==1
  basekeep=first|(g.sum5_12.values*100000>=28*g.pixels.values)
  def record(name,mode,t,send):
   r=dict(group=group,direction=direction,name=name,mode=mode,area_pct=t,positive=np.sum(send&pos),negative=np.sum(send&neg),total=send.sum())
   for v,s in onsets.items():
    ids=np.where(g.video_id.values==v)[0]
    if not len(ids):continue
    j=ids[s-1]
    assert pos[j] and not pos[ids[:s-1]].any()
    q=send[j:ids[-1]+1][:np.cumprod(pos[j:ids[-1]+1]).sum()]
    f=round(g.fps.iloc[j])
    r[v]=np.argmax(q) if q.any() else -1
    r[v+'_5s']=sum(q[:5*f])
    pre=ids[:s-1]
    r[v+'_pre']=sum(send[pre]&neg[pre])
   rows.append(r)
  if direction=='down':record('gray','base',.028,basekeep)
  for name in d.columns[len(gt.columns):]:
   a=g[name].values*100/g.pixels.values
   t=np.sort(a[pos&~first])[-sum(basekeep&pos&~first)]
   record(name,'recall',t,first|(a>=t))
   t=np.nextafter(np.sort(a[neg&~first])[-sum(basekeep&neg&~first)-1],np.inf)
   record(name,'budget',t,first|(a>=t))
r=pd.DataFrame(rows)
r.to_csv('results.csv',index=False)
r['type']=r.name.str.extract('([a-z]+?)(?:rel|[0-9]|$)')
w=r.sort_values(['negative','total']).drop_duplicates(['group','direction','mode','type'])
w=w[w['mode']!='budget']
b=r[r['mode']=='budget'].sort_values('positive',ascending=False).drop_duplicates(['group','direction','type'])
w=pd.concat([w,b])
w.to_csv('selected.csv',index=False)
for j,g in w.groupby('group'):print(g.dropna(axis=1,how='all').drop(columns=['type','group']).round(4).to_string(index=False))
