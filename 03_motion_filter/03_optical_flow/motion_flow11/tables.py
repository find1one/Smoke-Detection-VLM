from run import *
M=r.read_csv(P/'metrics.csv');E=r.read_csv(P/'events.csv')
names={'naive':'Naive 相邻帧','sum4':'多帧累加','var8':'累加＋方差 8','var8.8':'累加＋方差 8.8','D10':'帧差 10 / 0.019%','D12':'帧差 12 / 0.028%','D10strict':'帧差 10 / 0.064%'}
def table(h,body):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [h,['---']+['---:']*(len(h)-1),*body])
def rate(x,n,d):
    a,b=int(x[n]),int(x[d])
    return f'{a}/{b} · {100*a/b:.2f}%' if b else '—'
def metrics(scope,s):
    rows=[]
    for x in M:
        if x['scope']!=scope or int(x['min_time'])!=s:continue
        t=[names[x['method']],rate(x,'positive_sent','positive'),rate(x,'negative_sent','negative'),rate(x,'sent','total')]
        if not s:
            n=int(x['regular_events'])
            t+=[x['regular_first']+'/'+str(n),x['regular_hits5']+'/'+str(n),x['regular_kept5']+'/'+str(5*n),x['aligned_kept5']+'/'+str(5*n)] if n else ['—']*4
        rows.append(t)
    return table(['方法','有烟保留','无烟送检','总送检']+([] if s else ['首秒触发','5 秒内触发','早期固定','早期对齐']),rows)
lines=['# 11 段同帧筛选结果','[方法与口径](README.md) · [逐窗口](decisions.csv) · [分组与单段](metrics.csv) · [首次送检](events.csv)','从片头固定每秒一次。首秒和 5 秒内触发按视频计数。早期固定和早期对齐分别统计起烟后前 5 秒固定采样和从标注起点采样的通过次数。']
for scope,title in [('all','全部 11 段'),('other7','拍摄速度未核实的 7 段'),('lapse4','非匀速缩时 4 段')]:
    lines+=['## '+title,metrics(scope,0)]
for mode in ['regular','aligned']:
    vs=['Fire1','fire20','fire23','fire28','Fire8']
    rows=[]
    for m in names:
        a={x['video']:x for x in E if x['method']==m and x['mode']==mode}
        rows.append([names[m]]+[a[v]['bits']+' · '+a[v]['lag_s'] for v in vs])
    lines+=['## '+('固定采样' if mode=='regular' else '对齐采样')+'的早期判定与首次延迟','五位序列依次对应前 5 个采样点，1 为通过。右侧数值为相对首个明确有烟帧的播放秒数，miss 表示首段连续有烟内没有通过。',table(['方法']+vs,rows)]
for s in [5,20]:
    lines+=['## 从第 '+str(s)+' 个播放秒开始计算','全体样本',metrics('all',s),'其余 7 段',metrics('other7',s),'缩时 4 段',metrics('lapse4',s)]
lines+=['## 逐视频有烟保留率与无烟送检率','各单元为有烟保留率 / 无烟送检率，单位为百分比。无该类标注时显示 —。']
def pair(x):return ' / '.join(f'{float(x[k]):.2f}' if x[k] else '—' for k in ('pos_pct','neg_pct'))
lines.append(table(['视频']+list(names.values()),[[v]+[pair(x) for x in M if x['min_time']=='0' and x['scope']==v] for v in r.reference()[0]]))
(P/'tables.md').write_text('\n\n'.join(lines),encoding='utf-8')
