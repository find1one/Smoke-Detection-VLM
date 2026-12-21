"""Integer area sweep and leave-one-video-out estimates. No future labels enter the motion score."""
from collections import defaultdict
from run_grid import HERE, METHODS, GRAY, LAPSE, base, sources, np

# Units of 0.001 percentage points. Exactly 370 levels including 0.050%.
AREAS=np.array([*range(1,101),*range(110,1001,10),*range(1100,10001,100),*range(11000,100001,1000)],np.int64)
KEYS=[(m,d) for m in METHODS for d in GRAY]
GRID=[(m,d,int(a)) for m,d in KEYS for a in AREAS]
TARGETS=(90,95,98)


def load():
    old,_=sources()
    groups=defaultdict(list)
    for r in base.read_csv(HERE/"scores.csv"):
        v=r["video_id"]
        seq=groups[v]
        prev=old[v][len(seq)]
        assert all(r[k]==prev[k] for k in ("video_id","frame_id","reference","smoke_gt","fps","pixels","group","full_history"))
        assert (v in LAPSE)==(r["group"]=="lapse4")
        for m in METHODS:
            values=[int(r[f"{m}_{d}"]) for d in GRAY]
            assert values==sorted(values,reverse=True) and 0<=min(values)<=max(values)<=int(r["pixels"])
            assert int(r[m+"_12"])==int(prev[m+"_px"])
        seq.append(r)
    assert {v:len(seq) for v,seq in groups.items()}=={v:len(seq) for v,seq in old.items()}
    return groups


def arrays(seq):
    y=np.array([r["smoke_gt"] for r in seq])
    size=np.array([int(r["pixels"]) for r in seq],np.int64)
    px=np.array([[int(r[f"{m}_{d}"]) for r in seq] for m,d in KEYS],np.int64)
    rank=px*100000//size
    rank[:,0]=100000  # mandatory first frame
    full=np.array([r["full_history"]=="1" for r in seq])
    return y,rank,full


def sweep(data,complete=False):
    y,rank,full=data
    cols=[]
    for label in ("1","0","U"):
        mask=(y==label)
        if complete:
            mask &= full
        count=int(mask.sum())
        values=np.concatenate([count-np.searchsorted(np.sort(a[mask]),AREAS) for a in rank])
        cols.extend((values,count-values))
    return np.array(cols).T


def info(counts):
    tp,fn,fp,tn,u,skip=map(int,counts)
    n=tp+fn+fp+tn+u+skip
    return dict(TP=tp,FN=fn,FP=fp,TN=tn,unknown_keep=u,frames=n,
                recall=tp/(tp+fn) if tp+fn else "",fpr=fp/(fp+tn) if fp+tn else "",
                keep=tp+fp+u,keep_rate=(tp+fp+u)/n if n else "")


def params(i):
    m,d,a=GRID[i]
    return dict(method=m,gray=d,area_percent=a/1000)


def best(counts,method,target,gray=None):
    # Minimize FP given required recall. Ties favor more TP, then fewer unknown calls.
    possible=[i for i,(m,d,a) in enumerate(GRID) if m==method and (gray is None or gray==d)
              and counts[i,0]*100>=target*(counts[i,0]+counts[i,1])]
    if not possible:
        return None
    return min(possible,key=lambda i:(counts[i,2],-counts[i,0],counts[i,4],-GRID[i][2],GRID[i][1]))


def onset(v,data,i):
    y,ranks,full=data
    if y[0]!="0":
        return None
    start=int(np.flatnonzero(y=="1")[0])
    stops=np.flatnonzero(y[start:]!="1")
    end=start+int(stops[0]) if len(stops) else len(y)
    hits=np.flatnonzero(ranks[i//len(AREAS),start:end]>=GRID[i][2])
    return dict(video_id=v,first_positive=start+1,first_run_end=end,
                full_history_at_start=int(full[start]),missed=int(not len(hits)),
                delay_frames=int(hits[0]) if len(hits) else "",
                first_sent=int(hits[0])+start+1 if len(hits) else "")


def main():
    data={v:arrays(seq) for v,seq in load().items()}
    by={v:sweep(s) for v,s in data.items()}
    full={v:sweep(s,True) for v,s in data.items()}
    cohorts={"other7":[v for v in data if v not in LAPSE],"lapse4":sorted(LAPSE),"all":list(data)}
    totals={g:sum(by[v] for v in vids) for g,vids in cohorts.items()}
    totals_full={g:sum(full[v] for v in vids) for g,vids in cohorts.items()}
    grid=[]; winners=[]; levels=[]; chosen=[]
    for g,counts in totals.items():
        for i in range(len(GRID)):
            grid.append(dict(group=g,**params(i),**info(counts[i])))
        for m in METHODS:
            for t in TARGETS:
                idx=best(counts,m,t)
                if idx is not None:
                    winners.append(dict(group=g,target=t,**params(idx),**info(counts[idx])))
                    if g=="other7":
                        chosen.append((f"seven_{t}",idx))
                for d in GRAY:
                    j=best(counts,m,t,d)
                    if g=="other7" and t==95 and d==12 and j is not None:
                        chosen.append(("gray12_95",j))
                    if j is None:
                        j=GRID.index((m,d,1))
                    levels.append(dict(group=g,target=t,reachable=int(counts[j,0]*100>=t*sum(counts[j,:2])),
                                       **params(j),**info(counts[j])))
    compare=[]; per_clip=[]; events=[]
    for m in METHODS:
        chosen.append(("fixed",GRID.index((m,12,50))))
        for d in GRAY:
            j=best(totals["other7"],m,95,d)
            if j is not None:
                for v in cohorts["other7"]:
                    e=onset(v,data[v],j)
                    if e:
                        events.append(dict(selection="by_gray_95",**params(j),**e))
    for reason,i in chosen:
        for g,counts in totals.items():
            compare.append(dict(selection=reason,group=g,**params(i),**info(counts[i])))
            compare.append(dict(selection=reason,group=g+"_full20",**params(i),**info(totals_full[g][i])))
        fire8=data["Fire8"]
        backlight=fire8[0][2491:]
        assert len(backlight)==508 and np.all(backlight=="1")
        sent=int((fire8[1][i//len(AREAS),2491:]>=GRID[i][2]).sum())
        compare.append(dict(selection=reason,group="Fire8_backlight",**params(i),
                            **info([sent,508-sent,0,0,0,0])))
        for v in by:
            per_clip.append(dict(selection=reason,video_id=v,**params(i),**info(by[v][i])))
            e=onset(v,data[v],i)
            if e:
                events.append(dict(selection=reason,**params(i),**e))
    cv=[]; folds=[]
    for t in TARGETS:
        for m in METHODS:
            test=np.zeros(6,dtype=np.int64)
            for v in cohorts["other7"]:
                train=totals["other7"]-by[v]
                i=best(train,m,t)
                assert i is not None
                test+=by[v][i]
                folds.append(dict(held_out=v,target=t,**params(i),**info(by[v][i])))
            cv.append(dict(method=m,target=t,**info(test)))
    for name,records in (("grid",grid),("winners",winners),("by_gray",levels),("compare",compare),
                         ("per_video",per_clip),("first_positive",events),("held_out",folds),("cv",cv)):
        base.write_csv(HERE/(name+".csv"),records)
    for r in winners+cv:
        if r.get("group","cv")!="all":
            print(r.get("group","cv"),r["method"],r["target"],r.get("gray"),r.get("area_percent"),
                  r["TP"],r["FP"],*(f"{r[k]:.3%}" for k in ("recall","fpr","keep_rate")))


if __name__=="__main__":
    main()
