"""Separate integer checks for the reported cutoffs and the original A1 controls."""
from collections import Counter
from fractions import Fraction
from run_morph import HERE, METHODS, base

scores=base.read_csv(HERE/"scores.csv")
fixed=base.read_csv(HERE/"metrics.csv")
previous=base.read_csv(HERE.parent/"motion_color20/metrics.csv")
targets=base.read_csv(HERE/"target_recall.csv")
assert len({(r["video_id"],r["frame_id"]) for r in scores})==len(scores)==35566
names={"all":"all","other7":"other7","lapse4":"lapse4","video":"video"}
for r in fixed:
    if r["method"]!="max3" or r["group"] not in names:
        continue
    old=next(p for p in previous if p["method"]=="A1" and p["group"]==names[r["group"]]
             and p["video_id"]==r["video_id"])
    for k in ("TP","FP","TN","FN","unknown_keep","frames","keep"):
        assert int(r[k])==int(old[k])

for g in ("all","lapse4","other7"):
    rows=[r for r in scores if g=="all" or r["group"]==g]
    for m in METHODS:
        first=Counter(r["smoke_gt"] for r in rows if r["frame_id"]=="1")
        bins=Counter((r["smoke_gt"],Fraction(int(r[m+"_px"]),int(r["pixels"])))
                     for r in rows if r["frame_id"]!="1")
        for r in fixed+targets:
            if r["method"]!=m or r["group"]!=g:
                continue
            threshold=Fraction(r.get("exact_cutoff","1/2000"))
            counts=first.copy()
            for (gt,area),n in bins.items():
                if area>=threshold:
                    counts[gt]+=n
            assert [counts["1"],counts["0"],sum(counts.values())]==[int(r[k]) for k in ("TP","FP","keep")]
            if "target_percent" in r:
                need=(int(r["target_percent"])*(int(r["TP"])+int(r["FN"]))+99)//100
                assert (counts["1"]>=need)==bool(int(r["reachable"]))
                if int(r["reachable"]):
                    assert counts["1"]-bins["1",threshold]<need
                else:
                    assert counts["1"]==int(r["TP"])+int(r["FN"])-bins["1",Fraction(0)]
print("All A1 controls, 27 fixed results and 81 target comparisons verified.")
