"""Make report tables from evaluated counts, retaining precision in CSV."""
from decimal import Decimal, ROUND_HALF_UP
from run_morph import HERE, METHODS, base

def pct(num,den):
    if not int(den):
        return "—"
    if int(num)<int(den) and int(num)*100000>=int(den)*99995:
        return "约 100%（差 1 帧）" if int(den)-int(num)==1 else "约 100%"
    return str((Decimal(int(num)*100)/Decimal(int(den))).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP))+"%"

def recall(r):
    return pct(r["TP"],int(r["TP"])+int(r["FN"]))

def fpr(r):
    return pct(r["FP"],int(r["FP"])+int(r["TN"]))

def load(name):
    return base.read_csv(HERE/(name+".csv"))

def table(header,rows):
    lines=["| "+" | ".join(header)+" |","|---|"+"---:|"*(len(header)-1)]
    lines.extend("| "+" | ".join(str(x) for x in row)+" |" for row in rows)
    return "\n".join(lines)

labels={m:({"0":"不去噪","3":"3×3","5":"5×5"}[m[-1]]+" · "+{"max":"最大块","top":"前三块","sum":"总面积"}[m[:-1]]) for m in METHODS}
metrics=load("metrics")
times={(r["group"],r["method"]):float(r["ms_per_pair"]) for r in load("cost")}
targets=load("target_recall")
content=["# 形态学去噪与面积计算结果","面积固定为 0.05% 时，耗时按每对图像计算，含两帧预处理和区域统计。最大块与前三块共用区域提取耗时。原 A1 对应 max3。各目标保留率表的数字是无烟送检率，门槛在各组内分别回看确定。"]
for group,name in [("other7","其余七段"),("lapse4","四段确认缩时"),("all","全部十一段")]:
    content.append("## "+name)
    rows=[r for r in metrics if r["group"]==group]
    content.append(table(["方法","有烟保留率","无烟送检率","总送检率","有烟送检","有烟跳过","无烟送检","毫秒/对"],
                         [[labels[r["method"]],recall(r),fpr(r),pct(r["keep"],r["frames"]),r["TP"],r["FN"],r["FP"],
                           "%.2f"%times[group,r["method"]]] for r in rows]))
    result=[]
    for m in METHODS:
        items=[r for r in targets if r["group"]==group and r["method"]==m]
        result.append([labels[m],*[fpr(r) if int(r["reachable"]) else "不可达" for r in items],
                       "%.6f%%"%(float(items[1]["area_fraction"])*100),recall(items[1])])
    content.append(table(["无烟送检率","保留 ≥90%","保留 ≥95%","保留 ≥98%","95% 档面积门槛","95% 档实际保留"],result))
content.append("## 首次有烟后到送检相隔的帧数")
first=load("first_positive")
content.append(table(["视频",*METHODS],[[v,*[r["delay_frames"] or "整段跳过" for r in first if r["video_id"]==v]]
                                      for v in sorted(set(r["video_id"] for r in first))]))
content.append("## 排除片头未满 20 秒的帧")
for group,label in [("other7_full20","其余七段"),("lapse4_full20","四段缩时")]:
    content.append(table([label,"比较帧数","有烟保留率","无烟送检率","总送检率"],
                         [[labels[r["method"]],r["frames"],recall(r),fpr(r),pct(r["keep"],r["frames"])]
                          for r in metrics if r["group"]==group]))
(HERE/"tables.md").write_text("\n\n".join(content)+"\n",encoding="utf8")
