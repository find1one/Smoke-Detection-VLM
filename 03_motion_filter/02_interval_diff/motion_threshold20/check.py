"""Recount the full sweep by direct integer comparisons. Check held-out predictions."""
from evaluate import *
from collections import Counter


def main():
    clips=load()
    cohort={v:("lapse4" if v in LAPSE else "other7") for v in clips}
    records=base.read_csv(HERE/"grid.csv")
    lookup={(r["group"],r["method"],int(r["gray"]),round(float(r["area_percent"])*1000)):r for r in records}
    assert len(lookup)==len(records)==17760
    for g in ("other7","lapse4","all"):
        batch=[r for v,seq in clips.items() if cohort[v]==g or g=="all" for r in seq]
        first=np.array([r["frame_id"]=="1" for r in batch])
        gt=np.array([r["smoke_gt"] for r in batch])
        positive=gt=="1"
        negative=gt=="0"
        pixels=np.array([int(r["pixels"]) for r in batch],dtype=np.int64)
        for m,d in KEYS:
            px=np.array([int(r[f"{m}_{d}"]) for r in batch],dtype=np.int64)
            for a in AREAS:
                required=(pixels*a+99999)//100000
                passed=(px>=required)|first
                r=lookup[g,m,d,a]
                actual=tuple(np.count_nonzero(k) for k in (passed,passed&positive,passed&negative))
                assert actual==tuple(int(r[k]) for k in ("keep","TP","FP"))
    for r in base.read_csv(HERE.parent/"motion_morph20/metrics.csv"):
        if r["method"] in METHODS and r["group"] in ("other7","lapse4","all"):
            assert all(lookup[r["group"],r["method"],12,50][k]==r[k] for k in ("TP","FP","TN","FN","keep"))
    for r in base.read_csv(HERE/"winners.csv"):
        t=int(r["target"])
        eligible=[x for x in records if x["group"]==r["group"] and x["method"]==r["method"]
                  and int(x["TP"])*100>=t*(int(x["TP"])+int(x["FN"]))]
        assert int(r["FP"])==min(int(x["FP"]) for x in eligible)
    folds=base.read_csv(HERE/"held_out.csv")
    for r in base.read_csv(HERE/"cv.csv"):
        test=[x for x in folds if (x["target"],x["method"])==(r["target"],r["method"])]
        assert len(test)==7 and {x["held_out"] for x in test}==set(clips)-LAPSE
        c=Counter()
        for x in test:
            a=round(float(x["area_percent"])*1000)
            k=x["method"]+"_"+x["gray"]
            c.update(s["smoke_gt"] for s in clips[x["held_out"]]
                     if s["frame_id"]=="1" or int(s[k])*100000>=a*int(s["pixels"]))
        assert (c["1"],c["0"],sum(c.values()))==(int(r["TP"]),int(r["FP"]),int(r["keep"]))
    print("Verified 17,760 grid rows, both prior controls, target minima and held-out counts.")


if __name__=="__main__":
    main()
