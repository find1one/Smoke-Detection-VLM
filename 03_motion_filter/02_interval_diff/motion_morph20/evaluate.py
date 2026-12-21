"""Group results, measure threshold tradeoffs, and compare first-positive runs."""
from collections import Counter, defaultdict
from itertools import takewhile
from fractions import Fraction
import json
from run_morph import HERE, LAPSE, METHODS, base, sources


def read_scores():
    old,_=sources()
    groups=defaultdict(list)
    for r in base.read_csv(HERE/"scores.csv"):
        v=r["video_id"]
        n=len(groups[v])+1
        ref=old[v][n-1]
        for k in ("frame_id","pixels","reference","full_history"):
            r[k]=int(r[k] or 0)
        assert r["frame_id"]==n==int(ref["frame_id"])
        assert r["smoke_gt"]==ref["smoke_gt"] and r["pixels"]==int(ref["pixels"])
        assert r["reference"]==int(ref["reference"] or 0)
        assert r["full_history"]==(n>20*float(ref["fps"]))
        assert (r["group"]=="lapse4")==(v in LAPSE)==(ref["group"]=="lapse4")
        for m in METHODS:
            px=r[m+"_px"]=int(r[m+"_px"])
            flag=r[m+"_keep"]=int(r[m+"_keep"])
            assert 0<=px<=r["pixels"] and (n>1 or px==0)
            assert flag==(n==1 or px/r["pixels"]>=.0005)
        assert r["max3_px"]==int(ref["A1_px"]) and r["max3_keep"]==int(ref["A1_keep"])
        for k in ("0","3","5"):
            assert r["max"+k+"_px"]<=r["top"+k+"_px"]<=r["sum"+k+"_px"]
        for mode in ("max","sum","top"):
            assert r[mode+"5_px"]<=r[mode+"3_px"]<=r[mode+"0_px"]
        groups[v].append(r)
    assert {v:len(rs) for v,rs in groups.items()}=={v:len(rs) for v,rs in old.items()}
    return groups


def ratio(a,b):
    return a/b if b else ""


def stats(rows,m,group,video="all",threshold=Fraction(1,2000)):
    a,b=threshold.numerator,threshold.denominator
    counts=Counter((r["smoke_gt"],r["frame_id"]==1 or r[m+"_px"]*b>=r["pixels"]*a)
                   for r in rows)
    tp,fn,fp,tn=[counts[k] for k in (("1",True),("1",False),("0",True),("0",False))]
    kept=tp+fp+counts["U",True]
    return dict(group=group,video_id=video,method=m,area_fraction=float(threshold),
                frames=len(rows),keep=kept,keep_rate=kept/len(rows),TP=tp,FN=fn,FP=fp,TN=tn,
                unknown_keep=counts["U",True],recall=ratio(tp,tp+fn),fpr=ratio(fp,fp+tn))


def cutoffs(rows,m):
    # Largest positive area threshold covering at least the target. Include all ties.
    positive=[r for r in rows if r["smoke_gt"]=="1"]
    ranks=sorted((Fraction(r[m+"_px"],r["pixels"]) for r in positive
                  if r["frame_id"]>1 and r[m+"_px"]>0),reverse=True)
    initial=sum(r["frame_id"]==1 for r in positive)
    for target in (90,95,98):
        need=(len(positive)*target+99)//100-initial
        possible=need<=len(ranks)
        threshold=ranks[need-1] if possible else Fraction(1,max(r["pixels"] for r in rows))
        yield target,possible,threshold


def onset(v,seq,m):
    i=next(i for i,r in enumerate(seq) if r["smoke_gt"]=="1")
    run=list(takewhile(lambda r:r["smoke_gt"]=="1",seq[i:]))
    k=next((k for k,r in enumerate(run) if r[m+"_keep"]),None)
    return dict(video_id=v,group=seq[0]["group"],method=m,first_positive=i+1,
                end=i+len(run),delay_frames=k if k is not None else "",
                first_sent=i+1+k if k is not None else "",missed_run=int(k is None),
                full_history_at_start=seq[i]["full_history"])


def main():
    groups=read_scores()
    timing=json.loads((HERE/"timing.json").read_text(encoding="utf8"))
    rows=[r for seq in groups.values() for r in seq]
    sets={g:[r for r in rows if r["group"]==g] for g in ("other7","lapse4")}
    sets["all"]=rows
    assert [len(rs) for rs in sets.values()]==[27574,7992,35566]
    report=[]
    targets=[]
    times=[]
    breakdown=[]
    first95=[]
    for name,seq in sets.items():
        full=[r for r in seq if r["full_history"]]
        clips=[t for t in timing["videos"] if groups[t["video_id"]][0]["group"]==name or name=="all"]
        for m in METHODS:
            entry=stats(seq,m,name)
            report.append(entry)
            report.append(stats(full,m,name+"_full20"))
            seconds=sum(t["seconds"][m] for t in clips)
            times.append(dict(group=name,method=m,seconds=seconds,pairs=len(seq)-len(clips),
                              ms_per_pair=seconds*1000/(len(seq)-len(clips))))
            for target,possible,threshold in cutoffs(seq,m):
                item=stats(seq,m,name,threshold=threshold)
                assert possible==(item["TP"]*100>=target*(item["TP"]+item["FN"]))
                targets.append(dict(target_percent=target,reachable=int(possible),
                                    exact_cutoff=str(threshold),**item))
                if name=="other7" and target==95:
                    for v,video_rows in groups.items():
                        if v not in LAPSE:
                            breakdown.append(stats(video_rows,m,"other7_cutoff95",v,threshold))
                            if video_rows[0]["smoke_gt"]=="0" and possible:
                                a,b=threshold.numerator,threshold.denominator
                                reranked=[dict(r,**{m+"_keep":int(r["frame_id"]==1 or r[m+"_px"]*b>=r["pixels"]*a)}) for r in video_rows]
                                first95.append(dict(exact_cutoff=str(threshold),**onset(v,reranked,m)))
                    rest=[r for r in seq if r["video_id"]!="fire20"]
                    breakdown.append(stats(rest,m,"other7_cutoff95","except_fire20",threshold))
                    _,ok,local=next(z for z in cutoffs(rest,m) if z[0]==95)
                    if ok:
                        breakdown.append(stats(rest,m,"recalibrated95","except_fire20",local))
            print(name,m,entry["TP"],entry["FP"],
                  *(f'{entry[k]:.3%}' for k in ("recall","fpr","keep_rate")),
                  round(times[-1]["ms_per_pair"],3),flush=True)
    report.extend(stats(seq,m,"video",v) for v,seq in groups.items() for m in METHODS)
    report.extend(stats(groups["Fire8"][2491:],m,"backlight","Fire8") for m in METHODS)
    first=[onset(v,seq,m) for v,seq in groups.items() if seq[0]["smoke_gt"]=="0" for m in METHODS]
    base.write_csv(HERE/"metrics.csv",report)
    base.write_csv(HERE/"target_recall.csv",targets)
    base.write_csv(HERE/"cost.csv",times)
    base.write_csv(HERE/"first_positive.csv",first)
    base.write_csv(HERE/"first_positive95.csv",first95)
    base.write_csv(HERE/"sensitivity95.csv",breakdown)


if __name__=="__main__":
    main()
