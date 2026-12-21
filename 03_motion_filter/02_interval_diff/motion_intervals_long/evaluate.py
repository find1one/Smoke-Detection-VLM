"""Validate keyed scores, compare full and common histories, and account for tied ranks."""
from collections import Counter, defaultdict
from itertools import takewhile
from run import ROOT, ALL, OLD, NEW, base, frozen


def ratio(a,b):
    return a/b if b else ""


def metrics(rows,m,group,video="all"):
    c=Counter((r["smoke_gt"],r[m+"_keep"]) for r in rows)
    tp,fn,fp,tn=(c[g,k] for g,k in (("1",1),("1",0),("0",1),("0",0)))
    sent=tp+fp+c["U",1]
    return dict(group=group,video_id=video,method=m,frames=len(rows),keep=sent,
                keep_rate=sent/len(rows),TP=tp,FN=fn,FP=fp,TN=tn,unknown_keep=c["U",1],
                recall=ratio(tp,tp+fn),fpr=ratio(fp,fp+tn))


def matched(groups,m):
    # Each clip has a fixed number of calls. All frames in the tie have the same probability.
    counts=Counter()
    total=0
    for rows in groups.values():
        budget=round(len(rows)*.30)
        total+=budget
        counts[rows[0]["smoke_gt"]]+=1
        scores=[(r[m+"_px"] if m!="random" else 0,r["smoke_gt"]) for r in rows[1:]]
        cutoff=sorted((s for s,g in scores),reverse=True)[budget-2]
        above=Counter(g for s,g in scores if s>cutoff)
        tied=Counter(g for s,g in scores if s==cutoff)
        share=(budget-1-sum(above.values()))/sum(tied.values())
        for g in ("0","1","U"):
            counts[g]+=above[g]+tied[g]*share
    assert abs(sum(counts.values())-total)<1e-6
    return dict(method=m,keep=total,expected_TP=counts["1"],expected_FP=counts["0"],
                expected_U=counts["U"],recall=counts["1"]/28580,fpr=counts["0"]/6801)


def onset(groups):
    for v,seq in groups.items():
        if seq[0]["smoke_gt"]!="0":
            continue
        start=next(i for i,r in enumerate(seq) if r["smoke_gt"]=="1")
        event=list(takewhile(lambda r:r["smoke_gt"]=="1",seq[start:]))
        fps=float(seq[0]["fps"])
        for m in ALL:
            k=next((i for i,r in enumerate(event) if r[m+"_keep"]),None)
            yield dict(video_id=v,method=m,first_positive=start+1,end=start+len(event),
                       first_sent=start+1+k if k is not None else "",missed_run=int(k is None),
                       delay_frames=k if k is not None else "",hit_first_second=int(k is not None and k<fps),
                       full_lag_at_first=int(start>=(1 if m=="adj" else int({**OLD,**NEW}[m]*fps+.5))))


def main():
    controls,_,audit=frozen()
    groups=defaultdict(list)
    rows=base.read_csv(ROOT/"scores.csv")
    for r in rows:
        v=r["video_id"]
        i=len(groups[v])
        old=controls[v][i]
        fps=float(old["fps"])
        assert int(r["frame_id"])==i+1 and old["smoke_gt"]==r["smoke_gt"]
        assert int(r["full_history"])==(i>=30*fps)
        assert r["capture_speed"]==audit[v]["capture_speed"]
        pixels=int(old["width"])*int(old["height"])
        assert pixels==int(r["pixels"])
        identical={}
        for m in ALL:
            d=1 if m=="adj" else int(fps*{**OLD,**NEW}[m]+.5)
            ref=max(1,i+1-d) if i else 0
            assert int(r[m+"_ref"] or 0)==ref
            px=r[m+"_px"]=int(r[m+"_px"])
            keep=r[m+"_keep"]=int(r[m+"_keep"])
            assert 0<=px<=pixels and keep==(i==0 or px/pixels>=.0005)
            assert identical.setdefault(ref,px)==px
            if m not in NEW:
                assert px==int(old[m+"_px"]) and keep==int(old[m+"_keep"])
            if m in ("adj","s3"):
                col="diff1" if m=="adj" else "diff3s"
                assert px==int(old[col+"_px"]) and keep==int(old[col+"_keep"])
        groups[v].append(r)
    assert len(rows)==35566 and {v:len(s) for v,s in groups.items()}=={v:len(s) for v,s in controls.items()}
    subsets={"all":rows,"common_30s":[r for r in rows if int(r["full_history"])]}
    for speed in sorted(set(r["capture_speed"] for r in rows)):
        subsets[speed]=[r for r in rows if r["capture_speed"]==speed]
    output=[metrics(batch,m,group) for group,batch in subsets.items() for m in ALL]
    output.extend(metrics(batch,m,"video",v) for v,batch in groups.items() for m in ALL)
    base.write_csv(ROOT/"metrics.csv",output)
    base.write_csv(ROOT/"first_positive.csv",list(onset(groups)))
    base.write_csv(ROOT/"matched_30.csv",[matched(groups,m) for m in (*ALL,"random")])
    for s in output:
        if s["group"]!="video":
            print(s["group"],s["method"],s["frames"],s["keep"],s["TP"],s["FP"],
                  *(f'{s[k]:.2%}' for k in ("keep_rate","recall","fpr")))


if __name__=="__main__":
    main()
