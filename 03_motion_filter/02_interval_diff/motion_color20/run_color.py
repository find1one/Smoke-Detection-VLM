"""Paired, native-resolution 20-second comparison. Use two sequential video readers."""
import csv, hashlib, io, json, sys, zipfile
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import cv2 as cv
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"motion_dense"))
import run_dense as base

ARCH=HERE.parent/"archive"
OLD=ARCH/"motion_intervals_long_2026-12-18_v1.zip"
BASE=ARCH/"motion_dense_2026-12-17_v1.zip"
METHODS=("A1","A2","A3","B1","B2","B3")
LAPSE={"Fire1","Fire2","Fire7","Fire8"}
ONES=np.ones((1,3),np.float32)


def sources():
    assert base.sha256(OLD)=="edeb5df2839bb6cc6cebf1f175bf606b9895e0eb73dde9cb250d6feec30968ff"
    assert base.sha256(BASE)=="ebeb67da93d367e4ece9bf0bf4b2498339df2a54038e2543d9f7d64e8d04c0e0"
    with zipfile.ZipFile(BASE) as z:
        mf=json.loads(z.read("manifest.json"))
        assert mf["files"]["motion_dense/run_dense.py"]==base.sha256(Path(base.__file__))
    groups=defaultdict(list)
    with zipfile.ZipFile(OLD) as z:
        for r in csv.DictReader(io.StringIO(z.read("motion_intervals_long/scores.csv").decode())):
            groups[r["video_id"]].append(r)
    return groups,mf["external_videos_sha256"]


def feature(img,m):
    if m[0]=="A":
        img=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    size={"1":1,"2":3,"3":5}[m[1]]
    return cv.GaussianBlur(img,(size,size),0) if size>1 else img


def mask(a,b):
    if a.ndim==2:
        return base.difference(a,b)
    # abs per channel, then sum > 36 (exactly mean > 12). Saturation at 255
    # cannot change a comparison against 36. Channel order is immaterial.
    summed=cv.transform(cv.absdiff(a,b),ONES)
    return cv.threshold(summed,36,255,cv.THRESH_BINARY)[1]


def measure(job):
    v,truth,sha=job
    path=base.source(base.VIDEOS,v)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=sha[path.name]:
            raise ValueError(v)
    t0=perf_counter()
    cap,ref=base.capture(path),base.capture(path)
    fps=float(truth[0]["fps"])
    lag=round(fps*20)
    assert abs(cap.get(cv.CAP_PROP_FPS)-fps)<.001
    out=[]
    times=Counter()
    previous_id=0
    try:
        for n,old in enumerate(truth,1):
            ok,img=cap.read()
            if not ok or n!=int(old["frame_id"]) or img.shape[0]*img.shape[1]!=int(old["pixels"]):
                raise ValueError((v,n))
            idx=max(1,n-lag) if n>1 else 0
            assert idx==int(old["s20_ref"] or 0)
            if idx!=previous_id:
                ok,past=ref.read()
                if not ok or previous_id+1!=idx or past.shape!=img.shape:
                    raise ValueError((v,n,idx))
                previous_id=idx
            r=dict(video_id=v,frame_id=n,reference=idx or "",fps=fps,pixels=old["pixels"],
                   smoke_gt=old["smoke_gt"],group="lapse4" if v in LAPSE else "other7",
                   full_history=int(n>lag))
            # Rotate order to share cache/scheduling effects among the six methods.
            j=n%6
            for m in METHODS[j:]+METHODS[:j]:
                px=0
                if idx:
                    t=perf_counter()
                    a,b=feature(img,m),feature(past,m)
                    binary=mask(a,b)
                    px=base.peak(binary)[0]
                    times[m]+=perf_counter()-t
                    if n in (2,lag+2,len(truth)) and m.startswith("B"):
                        check=np.abs(a.astype(np.int16)-b.astype(np.int16)).sum(axis=2)>36
                        assert np.array_equal(check,binary>0)
                r[m+"_px"]=px
                r[m+"_keep"]=int(n==1 or px*2000>=int(old["pixels"]))
            if (r["A3_px"],r["A3_keep"])!=(int(old["s20_px"]),int(old["s20_keep"])):
                raise ValueError(("baseline",v,n))
            out.append(r)
            if n%1000==0:
                print(v,n,len(truth),round(perf_counter()-t0,1),flush=True)
        if cap.read()[0]:
            raise ValueError(v)
    finally:
        cap.release()
        ref.release()
    base.write_csv(HERE/"parts"/(v+".csv"),out)
    meta=dict(video_id=v,frames=len(out),elapsed=perf_counter()-t0,seconds=dict(times))
    print("finished",v,len(out),round(meta["elapsed"],1),flush=True)
    return out,meta


if __name__=="__main__":
    cv.setNumThreads(1)
    (HERE/"parts").mkdir(exist_ok=True)
    groups,sha=sources()
    jobs=sorted([(v,rs,sha) for v,rs in groups.items()],key=lambda x:-len(x[1])*int(x[1][0]["pixels"]))
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=7) as pool:
        runs=list(pool.map(measure,jobs))
    rows=[r for rs,_ in runs for r in rs]
    assert len(rows)==35566
    base.write_csv(HERE/"scores.csv",rows)
    meta=dict(elapsed=perf_counter()-start,opencv=cv.__version__,numpy=np.__version__,workers=7,
              cv_threads=1,script=base.sha256(Path(__file__)),baseline=base.sha256(OLD),
              videos=[r for _,r in runs])
    (HERE/"timing.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print("elapsed",meta["elapsed"])
