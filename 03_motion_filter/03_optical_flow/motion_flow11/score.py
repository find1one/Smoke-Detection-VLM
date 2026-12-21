from run import *
from collections import Counter
truth,_,_=r.reference()
dense={(x['video_id'],int(x['frame_id'])):x for x in r.read_csv(r.HERE/'results/scores.csv')}
diff={(x['video_id'],int(x['frame_id'])):x for x in r.read_csv(P.parent/'motion_threshold20/scores.csv')}
assert len(diff)==len(dense)==35566
methods=['naive','sum4','var8','var8.8','D10','D12','D10strict']
allrows=[];events=[];summary=[]
def fraction(x,y):return round(x*100/y,5) if y else ''
for v,ys in truth.items():
    if not (P/(v+'.csv')).exists():continue
    raw=r.read_csv(P/(v+'.csv'))
    group=diff[v,1]['group']
    fps=int(raw[0]['fps'])
    onset=ys.index('1')+1
    end=next((i for i in range(onset,len(ys)) if ys[i]!='1'),len(ys))
    current=[]
    for x in raw:
        i=int(x['frame']); b=dense[v,i];d=diff[v,i]
        assert x['gt']==ys[i-1]==d['smoke_gt']==b['smoke_gt'] and fps==float(b['fps'])==float(d['fps'])
        assert i==1 or int(d['reference'])==max(1,i-20*fps)
        size=int(d['pixels'])
        assert size==int(b['width'])*int(b['height'])
        def passes(level,cut):return int(i==1 or int(d['sum5_'+str(level)])*100000>=size*cut)
        assert (int(x['px4'])*10000>=5*size)==(int(x['candidates'])>0)
        item=dict(**x,group=group,time_s=round((i-1)/fps,5),naive=int(b['flow_keep']),sum4=int(i==1 or int(x['candidates'])>0),
                  D10=passes(10,19),D12=passes(12,28),D10strict=passes(10,64))
        for t in (8,8.8):item['var'+str(t)]=int(i==1 or float(x['score'])>t)
        current.append(item)
    allrows+=current
    if ys[0]!='0':continue
    for mode in ['regular','aligned']:
        seq=[x for x in current if x[mode]=='1' and onset<=int(x['frame'])<=end]
        early=[x for x in seq if int(x['frame'])<onset+5*fps]
        assert len(early)==5 and all(x['gt']=='1' for x in seq)
        for m in methods:
            first=next((int(x['frame']) for x in seq if x[m]),None)
            events.append(dict(video=v,group=group,mode=mode,method=m,onset=onset,last=end,first=first,
                lag_s=round((first-onset)/fps,4) if first else 'miss',hit1=early[0][m],
                kept5=sum(x[m] for x in early),bits=''.join(str(x[m]) for x in early),
                frames=' '.join(x['frame'] for x in early)))
def summarize(tag,vs,skip):
    a=[x for x in allrows if x['video'] in vs and x['regular']=='1' and x['time_s']>=skip]
    if not a:return
    c=Counter(x['gt'] for x in a)
    for m in methods:
        k=Counter(x['gt'] for x in a if x[m])
        q=dict(scope=tag,min_time=skip,method=m,positive=c['1'],positive_sent=k['1'],pos_pct=fraction(k['1'],c['1']),negative=c['0'],negative_sent=k['0'],neg_pct=fraction(k['0'],c['0']),unknown=c['U'],unknown_sent=k['U'],total=len(a),sent=sum(k.values()),sent_pct=fraction(sum(k.values()),len(a)))
        for mode in ['regular','aligned']:
            ev=[x for x in events if x['video'] in vs and x['method']==m and x['mode']==mode] if skip==0 else []
            q.update({mode+'_events':len(ev),mode+'_first':sum(x['hit1'] for x in ev),mode+'_hits5':sum(x['kept5']>0 for x in ev),mode+'_kept5':sum(x['kept5'] for x in ev),mode+'_pct':fraction(sum(x['kept5'] for x in ev),5*len(ev))})
        summary.append(q)
        if tag=='all' and not skip:print(m,q['pos_pct'],q['neg_pct'],q['sent_pct'],q['regular_kept5'],q['aligned_kept5'])
print(Counter(x['video'] for x in allrows))
for skip in [0,5,20]:
    summarize('all',truth,skip)
    for g in ['other7','lapse4']:summarize(g,[v for v in truth if diff[v,1]['group']==g],skip)
    summarize('previous3',['fire20','fire23','fire28'],skip)
    for v in truth:summarize(v,[v],skip)
if len({x['video'] for x in allrows})==11:
    for file,data in [('decisions',allrows),('events',events),('metrics',summary)]:r.write_csv(P/(file+'.csv'),data)
    print('final',len(allrows),len(events),len(summary))
