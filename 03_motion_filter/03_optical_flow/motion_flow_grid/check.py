from run_grid import *
from itertools import groupby,takewhile
ref=r.read_csv(r.HERE/'results/scores.csv')
videos={v:list(rows) for v,rows in groupby(ref,key=lambda x:x['video_id'])}
areas={v:r.read_csv(ROOT/(v+'.csv')) for v in videos}
assert all(x['flow_px']==y['px_0.5'] for v in videos for x,y in zip(videos[v],areas[v]))
events=r.read_csv(ROOT/'onsets.csv')
for row in r.read_csv(ROOT/'grid.csv'):
    if row['group']!='all':continue
    total=pos=neg=hit=early=0
    for v,old in videos.items():
        keep=[i==0 or int(x['px_'+row['displacement']])/int(x['height'])/int(x['width'])*100+1e-12>=float(row['area_pct']) for i,x in enumerate(areas[v])]
        total+=sum(keep)
        for y,k in zip(old,keep):
            if k and y['smoke_gt']=='0':neg+=1
            if k and y['smoke_gt']=='1':pos+=1
        if old[0]['smoke_gt']=='0':
            first=next(i for i,x in enumerate(old) if x['smoke_gt']=='1')
            zone=list(takewhile(lambda x:x[0]['smoke_gt']=='1',zip(old[first:],keep[first:])))
            fps=round(float(old[0]['fps']))
            delay=next((str(i) for i,(_,k) in enumerate(zone) if k),'')
            assert delay==next(e['delay_frames'] for e in events if e['video']==v and all(e[t]==row[t] for t in ('displacement','area_pct')))
            early+=sum(k for _,k in zone[:5*fps])
            hit+=any(k for _,k in zone[:fps])
    assert [total,pos,neg,hit,early]==[int(row[k]) for k in ('sent','pos_sent','neg_sent','hit1','sent5')]
print('Checked all 16 settings and 80 onsets')
