"""Generate readable threshold summaries from the evaluated counts."""
from run_grid import HERE,base

def read(name):
    return base.read_csv(HERE/(name+".csv"))

def pct(r,k):
    return f"{float(r[k]):.2%}" if r[k] else "—"

def table(headers,rows):
    body=["| "+" | ".join(headers)+" |","|---|"+"---:|"*(len(headers)-1)]
    body.extend("| "+" | ".join(str(x) for x in line)+" |" for line in rows)
    return "\n".join(body)

names={"max3":"3×3 最大块","sum5":"5×5 总面积"}
choice={"fixed":"原门槛","gray12_95":"灰度差 12 对齐 95%","seven_90":"七段选 90%","seven_95":"七段选 95%","seven_98":"七段选 98%"}
def param(r):
    return [names[r["method"]],r["gray"],f'{float(r["area_percent"]):.3f}%']
def score(r):
    return [pct(r,"recall"),pct(r,"fpr"),pct(r,"keep_rate"),r["FN"],r["FP"]]

headers=["规则","灰度差","面积门槛","有烟保留率","无烟送检率","总送检率","有烟跳过","无烟送检"]
lines=["# 灰度差与面积门槛组合结果",
       "在达到保留目标的组合里优先选无烟送检最少的。灰度差严格大于门槛，面积占比达到门槛即送检。"]
wins,compare,first,levels=map(read,["winners","compare","first_positive","by_gray"])
for g,label in [("other7","其余七段"),("lapse4","四段缩时"),("all","全部十一段")]:
    lines.append("## "+label+"内分别选参")
    lines.append(table(["保留目标",*headers],[[r["target"]+"%",*param(r),*score(r)] for r in wins if r["group"]==g]))
    if g!="other7":
        lines.append("### "+label+"沿用七段参数")
        lines.append(table(["参数来源",*headers],[[choice[r["selection"]],*param(r),*score(r)]
                      for r in compare if r["group"]==g and r["selection"] in ("seven_95","gray12_95","fixed")]))
lines.append("## 其余七段按灰度差对齐 95%")
lines.append("无法达标时列出最小面积门槛 0.001% 的结果。首段内未触发记为漏段，未达目标的组合不比较延迟。")
display=[]
for r in levels:
    if r["group"]!="other7" or r["target"]!="95":
        continue
    ev={x["video_id"]:x["delay_frames"] or "漏段" for x in first if x["selection"]=="by_gray_95"
        and x["gray"]==r["gray"] and x["method"]==r["method"]}
    display.append([*param(r),"是" if int(r["reachable"]) else "否",pct(r,"recall"),pct(r,"fpr"),
                    *[ev.get(v,"—") for v in ("fire20","fire23","fire28")]])
lines.append(table(["规则","灰度差","面积门槛","达标","有烟保留率","无烟送检率","fire20 延迟帧","fire23 延迟帧","fire28 延迟帧"],display))
lines.append("## 轮流留出一段视频")
lines.append("每轮用六段选参数，在未参与该轮选参的一段上计算结果。按帧合并七轮，实际门槛随训练视频变化。")
lines.append(table(["训练目标","规则",*headers[3:]],[[r["target"]+"%",names[r["method"]],*score(r)] for r in read("cv")]))
lines.append("## 片头达到完整 20 秒后")
lines.append(table(["范围","参数来源",*headers],[[("四段缩时" if r["group"]=="lapse4_full20" else "其余七段"),choice[r["selection"]],*param(r),*score(r)] for r in compare if r["group"] in ("other7_full20","lapse4_full20") and r["selection"] in ("fixed","seven_95","gray12_95")]))
(HERE/"tables.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")
