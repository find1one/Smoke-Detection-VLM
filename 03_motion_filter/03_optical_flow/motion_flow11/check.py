from run import *
from collections import Counter
M=r.read_csv(P/'metrics.csv');E=r.read_csv(P/'events.csv');W=r.read_csv(P/'decisions.csv')
old=r.read_csv(prev/'decisions.csv')
base=r.read_csv(r.HERE/'results/scores.csv')
d=r.read_csv(P.parent/'motion_threshold20/scores.csv')
ix={(x['video'],int(x['frame'])):x for x in W}
assert len(ix)==len(W)
B={(x['video_id'],int(x['frame_id'])):x for x in base}
D={(x['video_id'],int(x['frame_id'])):x for x in d}
assert set(B)==set(D)
truth,_,_=r.reference()
for v,labels in truth.items():
    fps=int(float(B[v,1]['fps']))
    reg=set(range(1,len(labels)+1,fps))
    start=labels.index('1')+1
    stop=start
    while stop<=len(labels) and labels[stop-1]=='1':stop+=1
    align=set(range(start,stop,fps)) if start!=1 else set()
    assert reg=={i for (name,i),x in ix.items() if name==v and x['regular']=='1'}
    assert align=={i for (name,i),x in ix.items() if name==v and x['aligned']=='1'}
    for k in reg|align:
        b=B[v,k];a=D[v,k];x=ix[v,k]
        assert x['gt']==labels[k-1]
        assert x['naive']==b['flow_keep']
        assert int(x['sum4'])==(k==1 or int(x['px4'])/int(a['pixels'])>=.0005)
        for t in ('8','8.8'):
            assert int(x['var'+t])==(k==1 or float(x['score'])>float(t))
        for method,level,cut in [('D10',10,.00019),('D12',12,.00028),('D10strict',10,.00064)]:
            assert int(x[method])==(k==1 or int(a['sum5_'+str(level)])/int(a['pixels'])>=cut)
    for e in E:
        if e['video']!=v:continue
        m=e['method']
        frames=sorted(i for i in (reg if e['mode']=='regular' else align) if start<=i<stop)
        assert e['bits']==''.join(ix[v,i][m] for i in frames[:5])
        assert int(e['kept5'])==e['bits'].count('1')
        assert e['first']==next((str(i) for i in frames if ix[v,i][m]=='1'),'')
assert len(E)==70
for x in old:
    key=x['video'],int(x['frame'])
    if key in ix:
        assert all(ix[key][m]==x['keep_'+k] for m,k in [('sum4','0'),('var8','8'),('var8.8','8.8')])
for q in M:
    v=q['scope'];m=q['method'];s=int(q['min_time'])
    def include(x):return v in ('all',x['video'],x['group']) or (v=='previous3' and x['video'] in ['fire20','fire23','fire28'])
    part=[x for x in W if include(x) and x['regular']=='1' and int(x['frame'])>int(x['fps'])*s]
    sent=[x for x in part if x[m]=='1']
    assert len(part)==int(q['total']) and len(sent)==int(q['sent'])
    for k,y in [('positive','1'),('negative','0'),('unknown','U')]:
        assert int(q[k+'_sent'])==sum(x['gt']==y for x in sent)
    if s==0:
        for mode in ['regular','aligned']:
            a=[x for x in E if include(x) and x['mode']==mode and x['method']==m]
            assert sum(x['bits'].count('1') for x in a)==int(q[mode+'_kept5'])
    if v=='previous3' and s==5 and m in ['naive','sum4','var8','var8.8']:
        assert (int(q['positive_sent']),int(q['negative_sent']),int(q['sent']))=={'naive':(1072,640,1727),'sum4':(1075,602,1693),'var8':(1065,528,1608),'var8.8':(1060,502,1577)}[m]
print('OK',len(ix),len(E),len(M),Counter(x['source'] for x in W))
