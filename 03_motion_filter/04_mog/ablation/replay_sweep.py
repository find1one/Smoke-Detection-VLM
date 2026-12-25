"""Replay all methods without raw videos or model weights. Python 3.10+ and NumPy."""
import argparse
import csv
import gzip
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
LAPSE={"Fire1","Fire2","Fire7","Fire8"}
CANDIDATES=[50,45,40,35,33,30,25,20,15,10,5,1]
ORDER=["Fire1","Fire8","fire20","fire23","fire28"]
def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def load(path):
    with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
        raw=list(csv.DictReader(f))
    a={k:np.array([r[k] for r in raw],dtype=(str if k in ("gt","video") else float if k=="fps" else np.int64)) for k in raw[0]}
    need(len(raw)==35566 and (a["gt"]=="1").sum()==28580 and (a["gt"]=="0").sum()==6801,"Unexpected cohort")
    for k in ("Qwen","YOLO","D","R"):
        need(np.isin(a[k],[0,1]).all(), k+" must be binary")
    return a

def write(file,rows):
    with file.open("x",encoding="utf-8-sig",newline="") as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def pct(x,y):
    return round(float(100*x/y),6) if y else ""

def delay(x):
    ii=np.flatnonzero(x)
    return int(ii[0]) if len(ii) else "MISS"

def trigger(hit,slices):
    """Match motion_hybrid11/evaluate.py. A new hit needs a full intervening second without a hit."""
    out=np.zeros_like(hit)
    for part,hold in slices:
        hits=np.flatnonzero(hit[part])
        starts=hits[np.diff(hits,prepend=-hold-1)>hold]
        out[part.start+starts]=True
    return out

def replay(a,grid):
    vid=a["video"]
    gt=a["gt"]
    pos=gt=="1"
    neg=gt=="0"
    first=a["frame"]==1
    pixels=a["width"]*a["height"]
    full=np.ones(len(vid),bool)
    lapse=np.isin(vid,list(LAPSE))
    starts=np.isin(vid,ORDER)
    masks=dict(all=full,other7=~lapse,lapse4=lapse,start_clear5=starts,start_smoke6=~starts,
               after_warmup=a["frame"]>30,exclude_fire20=vid!="fire20")
    slices=[]
    events={}
    for v in np.unique(vid):
        mask=vid==v
        idx=np.flatnonzero(mask)
        part=slice(idx[0],idx[-1]+1)
        fps=a["fps"][idx[0]]
        need(np.array_equal(a["frame"][part],np.arange(1,len(idx)+1)) and (a["fps"][part]==fps).all(),v)
        masks[v]=mask
        slices.append((part,math.ceil(fps)))
        if neg[idx[0]]:
            start=idx[pos[part]][0]
            end=next((i for i in range(start,part.stop) if not pos[i]),part.stop)
            events[v]=(slice(start,end),fps)
    need(set(events)==set(ORDER),"Onset videos differ")
    groups={k:np.flatnonzero(m) for k,m in masks.items()}
    tests=[("full",None,full),("D",None,a["D"]==1),("R",None,a["R"]==1)]
    for i in range(6):
        for t in (grid if i%2 else [50]):
            name=f"M{i}"
            tests.append((name,t,first|(a[name]*100000 >= t*pixels)))
    summary,delays=[],[]
    for name,t,keep in tests:
        key=dict(method=name,area_pct="" if t is None else f"{t/1000:.3f}")
        hits={"gate":keep,"Qwen":keep&(a["Qwen"]==1),"YOLO":keep&(a["YOLO"]==1)}
        triggers={k:trigger(x,slices) for k,x in hits.items() if k!="gate"}
        for group,g in groups.items():
            if group not in ("all","other7","lapse4") and t is not None and t not in CANDIDATES:continue
            P=pos[g]
            N=neg[g]
            p,n=int(P.sum()),int(N.sum())
            send=keep[g]
            sent=int(send.sum())
            tp0=int((send&P).sum())
            fp0=int((send&N).sum())
            row=dict(**key,group=group,frames=len(g),positive=p,negative=n,unknown=len(g)-p-n,
                     sent=sent,sent_unknown=sent-tp0-fp0,keep_pct=pct(sent,len(g)))
            for k,x in hits.items():
                h=x[g]
                tp,fp=int((h&P).sum()),int((h&N).sum())
                metrics=dict(TP=tp,FP=fp,TN=n-fp,FN=p-tp,recall_pct=pct(tp,p),FPR_pct=pct(fp,n),
                             precision_pct=pct(tp,tp+fp),F1_pct=pct(2*tp,p+tp+fp))
                if k!="gate":
                    metrics.update(sent_smoke_missed=tp0-tp,false_triggers=int((triggers[k][g]&N).sum()))
                row.update({k+"_"+a1:b for a1,b in metrics.items()})
            summary.append(row)
        for v in ORDER:
            seg,fps=events[v]
            r=dict(**key,video=v,start_id=int(a["frame"][seg.start]),end_id=int(a["frame"][seg.stop-1]),fps=fps)
            for k,x in hits.items():
                z=x[seg]
                first_hit=delay(z)
                r[k+"_delay_frames"]=first_hit
                r[k+"_delay_play_s"]="MISS" if first_hit=="MISS" else round(first_hit/fps,6)
                r[k+"_count"]=int(z.sum())
                r[k+"_in_first_5s"]=int(z[:round(5*fps)].sum())
                if k!="gate":
                    r[k+"_active_before"]=int(x[seg.start-math.ceil(fps):seg.start].any())
                    r[k+"_new_trigger_delay"]=delay(triggers[k][seg])
            delays.append(r)
    return summary,delays

def validate(stats,events):
    lookup={(r["method"],r["area_pct"],r["group"]):r for r in stats}
    on={(r["method"],r["area_pct"],r["video"]):r for r in events}
    for pair in ("01","23","45"):
        path=ROOT/"archive"/("M"+pair)
        for fname in ("cached_replay","summary","per_video","events"):
            with (path/(fname+".csv")).open(encoding="utf-8-sig",newline="") as f:
                for r in csv.DictReader(f):
                    m=r["method"]
                    if fname=="events":
                        ref=on[m,"0.050",r["video_id"]]
                        for h,col in [("gate","delay_frames"),("Qwen","Qwen_first_tp_delay_frames"),("YOLO","YOLO_first_tp_delay_frames")]:
                            if col in r:
                                need(str(ref[h+"_delay_frames"])==(r[col] or "MISS"),(m,col,r["video_id"]))
                        continue
                    if r["group"]=="exclude_first":continue
                    ref=lookup[m,"0.050",r["group"]]
                    model=r.get("model","gate")
                    for field in ("TP","FP","TN","FN"):
                        need(int(r[field])==ref[model+"_"+field],(m,model,field,r["group"]))
                    need(int(r["sent"])==ref["sent"],(m,"sent"))
    with (ROOT/"archive/optimized_comparison.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            ref=lookup[r["config"],"",r["group"]]
            cols=("sent","gate_TP","gate_FP","YOLO_TP","YOLO_FP","YOLO_false_triggers")
            need(tuple(ref[k] for k in cols)==tuple(int(r[k]) for k in ("sent","sent_pos","sent_neg","tp","fp","false_triggers")),r["config"])
    need([(lookup["full","","all"][k+"_TP"],lookup["full","","all"][k+"_FP"]) for k in ("Qwen","YOLO")]==[(27695,1624),(20176,258)],"Full-frame outputs differ")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,default=ROOT/"archive/frames.csv.gz")
    ap.add_argument("--out",type=Path,default=ROOT/"recomputed")
    args=ap.parse_args()
    stats,events=replay(load(args.input),range(50,0,-1))
    validate(stats,events)
    args.out.mkdir(parents=True,exist_ok=False)
    write(args.out/"summary.csv",[r for r in stats if r["group"]=="all"])
    write(args.out/"groups.csv",[r for r in stats if r["group"]!="all"])
    write(args.out/"first_smoke.csv",events)
    write(args.out/"comparison.csv",[r for r in stats if r["group"]=="all" and (r["area_pct"] in ("","0.050") or (r["method"]=="M5" and r["area_pct"] in ("0.040","0.033","0.030","0.020")))])
    print("PASS: all six MOG2 runs and D/R controls verified, results in",args.out)
