from run_grid import *
from itertools import product
truth,_,_=r.reference()
old=r.read_csv(r.HERE/'results/scores.csv')
V={}
for v,labels in truth.items():
    if not (ROOT/(v+'.csv')).exists():continue
    rows=r.read_csv(ROOT/(v+'.csv'))
    ref=[x for x in old if x['video_id']==v]
    assert len(rows)==len(ref)==len(labels)
    for i,(x,y) in enumerate(zip(rows,ref)):
        assert all(x[k]==y[k] for k in ('video_id','frame_id','width','height','smoke_gt')) and x['smoke_gt']==labels[i]
        assert abs(float(x['fps'])-float(y['fps']))<.001
    area=np.array([[int(x[f'px_{d}']) for x in rows] for d in D])
    base=np.array([int(x['flow_px']) for x in ref])
    size=int(rows[0]['width'])*int(rows[0]['height'])
    print(v,len(rows),'pixel mismatches',sum(area[0]!=base))
    V[v]=(np.array(labels),area,size,round(float(rows[0]['fps'])),np.array([int(x['flow_keep']) for x in ref]))
def rate(n,t):return round(100*n/t,4) if t else ''
per=[];events=[];grid=[]
for j,a in product(range(4),A):
    key=dict(displacement=D[j],area_pct=a/100)
    part=[]
    for v,(y,area,size,fps,base) in V.items():
        keep=area[j]*10000>=size*a
        keep[0]=True
        assert np.all(keep<=base)
        if j==0 and a==5:assert np.array_equal(keep,base)
        q=dict(**key,video=v,total=len(y),sent=int(sum(keep)),pos=int(sum(y=='1')),pos_sent=int(sum(keep&(y=='1'))),neg=int(sum(y=='0')),neg_sent=int(sum(keep&(y=='0'))),early=0,first=0,hit1=0,hit5=0,n5=0,sent5=0)
        if y[0]=='0':
            b=np.flatnonzero(y=='1')[0]
            e=next((i for i in range(b,len(y)) if y[i]!='1'),len(y))
            hits=np.flatnonzero(keep[b:e])
            lag=int(hits[0]) if len(hits) else None
            win=keep[b:min(e,b+5*fps)]
            q.update(early=1,first=int(keep[b]),hit1=int(any(win[:fps])),hit5=int(any(win)),n5=len(win),sent5=int(sum(win)))
            events.append(dict(**key,video=v,start=b+1,end=e,first_sent=b+lag+1 if lag!=None else '',delay_frames=lag,delay_playback_s=round(lag/fps,4) if lag!=None else '',hit1=q['hit1'],hit5=q['hit5'],sent5=q['sent5'],n5=len(win)))
        part.append(q)
    def metrics(q):
        return dict(**q,neg_pct=rate(q['neg_sent'],q['neg']),pos_pct=rate(q['pos_sent'],q['pos']),sent_pct=rate(q['sent'],q['total']),early5_pct=rate(q['sent5'],q['n5']))
    per.extend(map(metrics,part))
    for name,subset in [('all',part),('seven',[x for x in part if x['video'].startswith('fire') or x['video']=='Fire5']),('timelapse',[x for x in part if x['video'] in ['Fire1','Fire2','Fire7','Fire8']])]:
        if not subset:continue
        z=metrics(dict(**key,group=name,**{k:sum(x[k] for x in subset) for k in list(part[0])[3:]}))
        grid.append(z)
        if name=='all':print(*[z[k] for k in ('displacement','area_pct','first','hit1','hit5','early5_pct','neg_pct','pos_pct','sent_pct')])
if len(V)==11:
    assert [grid[0][k] for k in ('sent','pos_sent','neg_sent','hit1')]==[26312,19850,6300,5]
    for name,data in [('grid',grid),('per_video',per),('onsets',events)]:r.write_csv(ROOT/(name+'.csv'),data)
