from compute import *
import math
rows=[];groups={}
original={(x['video'],x['frame']):x for x in r.read_csv(previous/'decisions.csv')}
for v in V:
    a=r.read_csv(P/(v+'.csv'))
    for x in a:
        old=original[v,x['frame']]
        assert int(old['4px_0.05pct'])==int(float(x['score'])>0)
        x['frame']=int(x['frame']);x['score']=float(x['score'])
    on=next(x['frame'] for x in a if x['offset_s']=='0')
    fps=int(a[0]['fps'])
    e=[x for x in a if x['offset_s']!='' and x['frame']>=on]
    end=next(x['frame'] for x in e if x['gt']!='1')
    reg=[x for x in a if x['regular']=='1']
    groups[v]=dict(pos=[x for x in reg if x['gt']=='1'],neg=[x for x in reg if x['gt']=='0'],total=reg,aligned=e[:5],regular=[x for x in reg if on<=x['frame']<on+5*fps],on=on,fps=fps,seq=[x for x in e if x['frame']<=dict(fire20=1837,fire23=504,fire28=5676)[v]],seq_reg=[x for x in reg if on<=x['frame']<=dict(fire20=1837,fire23=504,fire28=5676)[v]])
    rows.extend(a)
def limit(vs):
    return min(x['score'] for v in vs for k in ['aligned','regular'] for x in groups[v][k])
def measure(v,t):
    a=groups[v]
    q=dict(video=v,threshold=t)
    for k in ['pos','neg','total','aligned','regular']:
        q[k]=sum(x['score']>t for x in a[k])
        q[k+'_n']=len(a[k])
    for k in ['seq','seq_reg']:
        q[k+'_delay']=next((round((x['frame']-a['on'])/a['fps'],4) for x in a[k] if x['score']>t),'miss')
    return q
bound=limit(V)
print('bound',bound)
for v in V:
    print(v,[[round(x['score'],2) for x in groups[v][k]] for k in ['aligned','regular']])
thresholds=sorted(set([0,1,2,3,4,5,6,7,8,8.5,8.8,9,10,12,15,20,25,30,40,50,75,100,math.ceil(bound)-1,math.nextafter(bound,0)]))
grid=[];per=[]
for t in thresholds:
    part=[measure(v,t) for v in V]
    per.extend(part)
    q=dict(threshold=t)
    for k in ['pos','neg','total','aligned','regular']:
        q[k]=sum(x[k] for x in part)
        n=sum(x[k+'_n'] for x in part)
        q[k+'_pct']=round(q[k]*100/n,5)
    for x in part:
        for k in ['seq_delay','seq_reg_delay','pos','neg','aligned','regular']:q[x['video']+'_'+k]=x[k]
    grid.append(q)
    print(t,*[q[k] for k in ['pos','neg','total','aligned','regular']],[(x['seq_delay'],x['seq_reg_delay']) for x in part])
assert len(rows)==3524 and [grid[0][k] for k in ('pos','neg','total','aligned','regular')]==[1075,602,1693,15,15]
held=[measure(v,math.ceil(limit([w for w in V if w!=v]))-1) for v in V]
for x in rows:
    for t in thresholds:
        if t!=math.nextafter(bound,0):x['keep_'+str(t)]=int(x['score']>t)
for name,data in [('grid',grid),('per_video',per),('held_out',held),('decisions',rows)]:r.write_csv(P/(name+'.csv'),data)

