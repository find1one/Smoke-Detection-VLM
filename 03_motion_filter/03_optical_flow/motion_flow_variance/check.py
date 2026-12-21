import csv,math,collections
from pathlib import Path
P=Path(__file__).resolve().parent
def read(name):
    with (P/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=read('decisions')
grid=read('grid')
per=read('per_video')
vs=['fire20','fire23','fire28']
for v,on,last,fps in zip(vs,[281,107,781],[1837,504,5676],[9,7,25]):
    data={int(x['frame']):x for x in rows if x['video']==v}
    reg=collections.defaultdict(list)
    for x in read(v+'_regions'):
        var=float(x['mean_square'])-float(x['mean_u'])**2-float(x['mean_v'])**2
        assert abs(var-float(x['var']))<1e-7
        reg[int(x['frame'])].append((float(x['mag']),float(x['var'])))
    for i,x in data.items():
        assert int(x['candidates'])==len(reg[i])
        assert float(x['score'])==max((m/z for m,z in reg[i]),default=0)
    for q in [x for x in per if x['video']==v]:
        t=float(q['threshold'])
        keep={i for i,x in data.items() if float(x['score'])>t}
        if t.is_integer():
            assert keep=={i for i in data if any(m>z*t for m,z in reg[i])}
        regular={i for i in keep if (i-1)%fps==0}
        assert len(regular)==int(q['total'])
        for label,k in [('1','pos'),('0','neg')]:
            assert sum(data[i]['gt']==label for i in regular)==int(q[k])
        for k,s in [('aligned',{i for i in keep if (i-on)%fps==0}),('regular',regular)]:
            assert sum(on<=i<on+5*fps for i in s)==int(q[k])
            delay=min((i-on for i in s if on<=i<=last),default=None)
            assert ('miss' if delay==None else str(round(delay/fps,4)))==q['seq_delay' if k=='aligned' else 'seq_reg_delay']
for g in grid:
    for k in ['pos','neg','aligned','regular','total']:
        assert sum(int(q[k]) for q in per if q['threshold']==g['threshold'])==int(g[k])
def tri(q,k):return ' / '.join(q[v+'_'+k] for v in vs)
def table(h,b):return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [h,['---']*len(h),*b])
def name(x):return x['threshold'] if len(x['threshold'])<10 else '样本上限'
txt=['# 光流方差筛选对照','三元组按 fire20、fire23、fire28 排列，延迟单位为播放秒。0 表示关闭方差筛选。样本上限行采用略低于两种早期采样最低得分的门槛，表示全保留时最多能过滤多少样本，不作为部署参数。',table(['阈值','对齐 /15','固定 /15','有烟保留','无烟送检','总送检','对齐延迟','固定延迟'],[[name(x),x['aligned'],x['regular'],*[f'{float(x[k+"_pct"]):.2f}%' for k in ['pos','neg','total']],tri(x,'seq_delay'),tri(x,'seq_reg_delay')] for x in grid]),'## 逐视频送检数','常规有烟分母分别为 173、712、197，无烟分母分别为 474、150、40。每段早期各 5 次。',table(['阈值','有烟','无烟','对齐早期','固定早期'],[[name(x),*[tri(x,k) for k in ['pos','neg','aligned','regular']]] for x in grid])]
(P/'tables.md').write_text('\n\n'.join(txt),encoding='utf-8')
print('verified',len(rows),len(grid),len(per))

