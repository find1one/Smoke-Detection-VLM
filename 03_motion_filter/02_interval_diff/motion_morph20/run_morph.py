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
OLD=ARCH/"motion_color20_2026-12-18_v1.zip"
BASE=ARCH/"motion_dense_2026-12-17_v1.zip"
METHODS=tuple(f"{kind}{k}" for k in (0,3,5) for kind in ("max","sum","top"))
LAPSE={"Fire1","Fire2","Fire7","Fire8"}
KERNELS={k:np.ones((k,k),np.uint8) for k in (3,5)}
def sources():
    assert base.sha256(OLD)=="b98d4d0ae70f693b722e5add3dc38821bd11ecf341618c3d827a94c937f88dff"
    assert base.sha256(BASE)=="ebeb67da93d367e4ece9bf0bf4b2498339df2a54038e2543d9f7d64e8d04c0e0"
    with zipfile.ZipFile(BASE) as z:
        mf=json.loads(z.read("manifest.json"))
        assert mf["files"]["motion_dense/run_dense.py"]==base.sha256(Path(base.__file__))
    groups=defaultdict(list)
    with zipfile.ZipFile(OLD) as z:
        for r in csv.DictReader(io.StringIO(z.read("motion_color20/scores.csv").decode())):
            groups[r["video_id"]].append(r)
    return groups,mf["external_videos_sha256"]


def regions(binary):
    n,_,stats,_=cv.connectedComponentsWithStatsWithAlgorithm(binary,8,cv.CV_32S,cv.CCL_GRANA)
    areas=stats[1:,cv.CC_STAT_AREA]
    return (int(areas.max()),int(np.partition(areas,-3)[-3:].sum() if n>4 else areas.sum())) if n>1 else (0,0)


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
            assert idx==int(old["reference"] or 0)
            if idx!=previous_id:
                ok,past=ref.read()
                if not ok or previous_id+1!=idx or past.shape!=img.shape:
                    raise ValueError((v,n,idx))
                previous_id=idx
            r=dict(video_id=v,frame_id=n,reference=idx or "",fps=fps,pixels=old["pixels"],
                   smoke_gt=old["smoke_gt"],group="lapse4" if v in LAPSE else "other7",
                   full_history=int(n>lag))
            if idx:
                t=perf_counter()
                gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
                binary=base.difference(gray,cv.cvtColor(past,cv.COLOR_BGR2GRAY))
                shared=perf_counter()-t
            for k in (0,3,5):
                largest=three=total=0
                if idx:
                    t=perf_counter()
                    clean=cv.morphologyEx(binary,cv.MORPH_OPEN,KERNELS[k]) if k else binary
                    pre=shared+perf_counter()-t
                    t=perf_counter()
                    total=cv.countNonZero(clean)
                    times[f"sum{k}"]+=pre+perf_counter()-t
                    t=perf_counter()
                    largest,three=regions(clean)
                    cost=pre+perf_counter()-t
                    times[f"max{k}"]+=cost
                    times[f"top{k}"]+=cost
                for kind,px in (("max",largest),("sum",total),("top",three)):
                    m=f"{kind}{k}"
                    r[m+"_px"]=px
                    r[m+"_keep"]=int(n==1 or px*2000>=int(old["pixels"]))
            if (r["max3_px"],r["max3_keep"])!=(int(old["A1_px"]),int(old["A1_keep"])):
                raise ValueError(("A1",v,n))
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
