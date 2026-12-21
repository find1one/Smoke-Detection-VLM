from run import *
from itertools import product
truth,_,_=r.reference()
old={(x['video'],x['frame']):x for x in r.read_csv(previous/'decisions.csv')}
settings=[('adjacent',None,None),('fixed',10,None)]+[(f'{d}px_{a/100:g}pct',d,a) for d,a in product(D,A)]
per=[];decisions=[]
for v in V:
    rows=r.read_csv(P/(v+'.csv'))
    onset=truth[v].index('1')+1
    end=next(i for i in range(onset,len(truth[v])+1) if truth[v][i-1]!='1')-1
    fps=int(rows[0]['fps'])
    for x in rows:
        b=old[v,x['frame']]
        assert int(b['candidate'])==int(int(x['px10'])>200)
        for name,d,a in settings:
            x[name]=int(b['baseline' if d is None else 'candidate']) if a is None else int(int(x['px'+str(d)])*10000>=int(x['width'])*int(x['height'])*a)
    decisions.extend(rows)
    reg=[x for x in rows if x['regular']=='1']
    event=[x for x in rows if x['offset_s']!='' and onset<=int(x['frame'])<=end]
    assert [int(x['offset_s']) for x in event]==list(range((end-onset)//fps+1))
    for name,d,a in settings:
        aligned=[int(x['offset_s']) for x in event if x[name]]
        regular=[int(x['frame'])-onset for x in reg if onset<=int(x['frame'])<=end and x[name]]
        q=dict(method=name,video=v,displacement=d,area_pct=a/100 if a else None,
               pos=sum(x['gt']=='1' for x in reg),pos_sent=sum(x[name] for x in reg if x['gt']=='1'),
               neg=sum(x['gt']=='0' for x in reg),neg_sent=sum(x[name] for x in reg if x['gt']=='0'),
               total=len(reg),sent=sum(x[name] for x in reg),early=sum(x[name] for x in event[:5]),first=event[0][name],
               early_bits=''.join(str(x[name]) for x in event[:5]),delay_s=min(aligned,default='miss'),
               regular_delay_s=round(regular[0]/fps,3) if regular else 'miss',
               regular_early=sum(t<5*fps for t in regular))
        per.append(q)
grid=[]
for name,d,a in settings:
    part=[x for x in per if x['method']==name]
    q=dict(method=name,displacement=d,area_pct=a/100 if a else None)
    for k in ['pos','pos_sent','neg','neg_sent','total','sent','early','first','regular_early']:q[k]=sum(x[k] for x in part)
    for k,n,t in [('pos_pct','pos_sent','pos'),('neg_pct','neg_sent','neg'),('sent_pct','sent','total')]:q[k]=round(q[n]*100/q[t],8)
    for x in part:
        for k in ['delay_s','early','regular_delay_s','neg_sent','pos_sent']:q[x['video']+'_'+k]=x[k]
    grid.append(q)
    print(name,q['early'],q['regular_early'],q['pos_pct'],q['neg_pct'],q['sent_pct'],[(x['delay_s'],x['early']) for x in part])
assert len(decisions)==len(old)==3524
assert [(x['pos_sent'],x['neg_sent'],x['early']) for x in grid[:2]]==[(1072,640,15),(799,395,8)]
for n,data in [('grid',grid),('per_video',per),('decisions',decisions)]:r.write_csv(P/(n+'.csv'),data)

