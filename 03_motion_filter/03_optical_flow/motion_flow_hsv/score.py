import csv,collections
from pathlib import Path
P=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (P/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
vids=['fire20','fire23','fire28']
base={(x['video_id'],x['frame_id']):int(x['flow_keep']) for x in read(P.parent/'motion_dense/results/scores.csv')}
out=[]
for v in vids:
    groups=collections.defaultdict(list)
    for x in read(P/(v+'_regions.csv')):
        m,z,s,b=[float(x[k]) for k in ('mag','var','S','V')]
        h=1.2*s+64<b<256-1.6*s
        groups[x['frame']].append(dict(candidate=True,flow=m>9*z,hsv=h,city=m>9*z and h,bilkent=m>5*z and s<90 and 60<b<255,normalized=m/30>9*z and h))
    for x in read(P/(v+'_windows.csv')):
        g=groups[x['frame']]
        assert len(g)==int(x['candidates'])
        row=dict(**x,baseline=base[v,x['frame']])
        for k in ('candidate','flow','hsv','city','bilkent','normalized'):row[k]=int(any(t[k] for t in g))
        assert row['city']<=min(row['flow'],row['hsv'])<=row['candidate']
        out.append(row)
save('decisions.csv',out)
stats=[]
for v in vids+['all']:
    a=[x for x in out if x['video']==v or v=='all']
    for k in list(a[0])[6:]:
        def cnt(g):return str(sum(x[k] for x in g))+'/'+str(len(g))
        def group(y):return cnt([x for x in a if x['regular']=='1' and x['gt']==y])
        early=[x for x in a if x['offset_s'] and 0<=int(x['offset_s'])<5]
        assert all(x['gt']=='1' for x in early)
        first=next((x['offset_s'] for x in a if x['offset_s'] and int(x['offset_s'])>=0 and x['gt']=='1' and x[k] and int(x['frame'])<={'fire20':1837,'fire23':504,'fire28':5676}[x['video']]),'miss') if v!='all' else ''
        stats.append(dict(video=v,method=k,pos=group('1'),neg=group('0'),early=cnt(early),delay_s=first))
        print(*stats[-1].values())
save('summary.csv',stats)
