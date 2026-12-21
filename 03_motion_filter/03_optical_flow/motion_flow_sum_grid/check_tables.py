import csv,math
from pathlib import Path
P=Path(__file__).resolve().parent
def read(n):
    with (P/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=read('decisions.csv')
grid=read('grid.csv')
per=read('per_video.csv')
assert len(grid)==22 and len(per)==66
old={(x['video'],x['frame']):x for x in read('../motion_flow_hsv/decisions.csv')}
assert len(set((x['video'],x['frame']) for x in rows))==len(old)==3524
for v,on,end,fps in [('fire20',281,1837,9),('fire23',107,504,7),('fire28',781,5676,25)]:
    sub={int(x['frame']):x for x in rows if x['video']==v}
    for g in grid:
        k=g['method']
        p=next(t for t in per if t['method']==k and t['video']==v)
        for i,x in sub.items():
            if k in ('fixed','adjacent'):y=int(old[v,str(i)]['candidate' if k=='fixed' else 'baseline'])
            else:
                lim=math.ceil(int(x['width'])*int(x['height'])*float(g['area_pct'])/100-1e-9)
                y=int(int(x['px'+g['displacement']])>=lim)
            assert y==int(x[k])
        reg=[x for i,x in sub.items() if (i-1)%fps==0]
        for label,col in [('1','pos_sent'),('0','neg_sent')]:
            assert sum(int(x[k]) for x in reg if x['gt']==label)==int(p[col])
        bits=''.join(sub[i][k] for i in range(on,end+1,fps))
        assert bits[:5]==p['early_bits'] and (str(bits.index('1')) if '1' in bits else 'miss')==p['delay_s']
        assert int(p['regular_early'])==sum(int(x[k]) for x in reg if on<=int(x['frame'])<on+5*fps)
for g in grid:
    for c in ('early','pos_sent','neg_sent','sent','first','regular_early'):
        assert int(g[c])==sum(int(x[c]) for x in per if x['method']==g['method'])
print('verified',len(rows),len(grid),len(per))
def table(h,body):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [h,['---']*len(h),*body])
def name(g):
    return {'adjacent':'相邻帧','fixed':'10 px，>200 像素'}.get(g['method'],g['displacement']+' px，'+g['area_pct']+'%')
def triple(g,key):
    return ' / '.join(g[v+'_'+key].replace('miss','未触发') for v in ['fire20','fire23','fire28'])
text=['# 5 秒多帧光流累加对照表','三元组均按 fire20、fire23、fire28 排列。前 5 秒按首次有烟对齐，每段 5 次。常规列从视频第 5 秒开始每整秒取样。延迟单位为播放秒。',table(['参数','对齐前 5 秒 /15','分段通过次数','对齐延迟','常规前 5 秒 /15','常规延迟','有烟保留','无烟送检','总送检'],[[name(g),g['early'],triple(g,'early'),triple(g,'delay_s'),g['regular_early'],triple(g,'regular_delay_s'),*[f'{float(g[c]):.2f}%' for c in ('pos_pct','neg_pct','sent_pct')]] for g in grid]),'## 各视频送检计数','常规有烟分母分别为 173、712、197，无烟分母分别为 474、150、40。',table(['参数','有烟送检数','无烟送检数','合计有烟 /1082','合计无烟 /664'],[[name(g),triple(g,'pos_sent'),triple(g,'neg_sent'),g['pos_sent'],g['neg_sent']] for g in grid])]
(P/'tables.md').write_text('\n\n'.join(text),encoding='utf-8')
