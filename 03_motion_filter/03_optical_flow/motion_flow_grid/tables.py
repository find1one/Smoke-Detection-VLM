from run_grid import *
grid=r.read_csv(ROOT/'grid.csv')
events=r.read_csv(ROOT/'onsets.csv')
per=r.read_csv(ROOT/'per_video.csv')
def key(x):return x['displacement'],x['area_pct']
def pct(x,k):return f"{float(x[k]):.2f}%"
def match(rows,x):return [e for e in rows if key(e)==key(x)]
def table(head,body):
    return '\n'.join(['| '+' | '.join(map(str,row))+' |' for row in [head,['---']*len(head),*body]])+'\n'
def label(x):return ' / '.join(key(x))+'%'
lines=['# 光流位移与最大运动区域面积联合对照','2026-12-19 · [全部统计](grid.csv) · [逐视频](per_video.csv) · [首次送检](onsets.csv) · [原实验](../motion_dense/README.md)',
'## 评价方法',
'11 段原分辨率视频共 35,566 帧。有烟 28,580 帧，无烟 6,801 帧，185 帧不确定仅参与总送检率。沿用原标注（含区间插值）。所有比例按帧数合并，不把各视频等权平均。首帧直接送检。',
'5 段片头无烟的视频从首次明确有烟开始，遇无烟或不确定即停止。首秒、前 5 秒按播放帧率取窗。首帧、首秒、5 秒内均统计至少送检一次的视频数。前 5 秒保留率按窗口内送检帧数计算。fire20 第 281 帧前有 16 帧不确定。首次送检可能来自背景运动，不能视为模型判烟或实际报警。',
'参数列依次为位移（像素）和最大连通区域占画面的百分比。每帧按原实验做 5×5 高斯平滑，计算指向上一帧的 Farnebäck 光流，位移严格大于门槛，3×3 开运算后取最大八连通区域，面积达到门槛即送检。每组首行为原基线。']
for group,title in [('all','全体'),('seven','拍摄速度未核实的七段'),('timelapse','非匀速缩时的 Fire1、Fire2、Fire7、Fire8')]:
    g=[x for x in grid if x['group']==group]
    assert len(g)==16
    lines+=['## '+title,f"有烟 {g[0]['pos']} 帧，无烟 {g[0]['neg']} 帧。可观察起烟的有 {g[0]['early']} 段。",table(['参数','首帧','首秒','5 秒内','前 5 秒保留','无烟送检','有烟保留','总送检'],[[label(x),x['first'],x['hit1'],x['hit5'],*[pct(x,k) for k in ('early5_pct','neg_pct','pos_pct','sent_pct')]] for x in g])]
g=[x for x in grid if x['group']=='all']
for data,title,func in [(events,'首次送检延迟帧数（0 表示立即送检，空缺用 — 表示）',lambda x:x['delay_frames'] or '—'),(events,'前 5 秒送检帧数 / 有烟帧数',lambda x:x['sent5']+'/'+x['n5']),( [x for x in per if int(x['neg'])],'各段无烟送检率',lambda x:pct(x,'neg_pct'))]:
    lines+=['## '+title,table(['参数']+[x['video'] for x in match(data,g[0])],[[label(x)]+[func(e) for e in match(data,x)] for x in g])]
lines+=['## 复现','在本目录依次运行 `python run_grid.py`、`python evaluate_grid.py` 和 `python tables.py`。计算脚本复用已有的同名视频 CSV，重新计算时需使用空的结果目录（将三个脚本复制到同级新目录）。逐帧文件 px_ 列是各位移门槛对应的最大块像素数。各组合在同一批数据上比较，未做独立样本验证。']
(ROOT/'tables.md').write_text('\n\n'.join(lines),encoding='utf-8')
