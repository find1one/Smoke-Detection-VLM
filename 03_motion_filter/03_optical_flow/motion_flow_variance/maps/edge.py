import sys,collections
from pathlib import Path
sys.path.insert(0,'..')
from compute import r,V
out=[]
for v,W,H in zip(V,[320,720,352],[240,576,288]):
 g=collections.defaultdict(list)
 for z in r.read_csv(Path('..')/(v+'_regions.csv')):
    x,y,w,h=[int(z[k]) for k in ['left','top','width','height']]
    g[z['frame']].append((float(z['ratio']),min(x,y,W-x-w,H-y-h)))
 for kind in ['0','1','early']:
    a=[g[z['frame']] for z in r.read_csv(Path('..')/(v+'.csv')) if (z['offset_s'] in list('01234') if kind=='early' else z['regular']=='1' and z['gt']==kind) and float(z['score'])>8.8]
    row=dict(video=v,group=kind,sent=len(a),top_touch=sum(max(b)[1]==0 for b in a),only_touch=sum(all(d==0 for s,d in b if s>8.8) for b in a),only_near5=sum(all(d<=5 for s,d in b if s>8.8) for b in a))
    print(row);out.append(row)
r.write_csv(Path('edge.csv'),out)
