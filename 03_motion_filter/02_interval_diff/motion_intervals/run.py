"""Compare playback lags at native resolution, importing the two frozen controls."""
import csv, hashlib, io, json, sys, time, zipfile
from pathlib import Path
from collections import deque, defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "motion_dense"))
import run_dense as base

ARCHIVE = ROOT.parent / "archive/motion_dense_2026-12-17_v1.zip"
NEW = {"s05":0.5, "s1":1, "s2":2, "s5":5, "s10":10}
ALL = ("adj","s05","s1","s2","s3","s5","s10")


def frozen():
    if base.sha256(ARCHIVE) != "ebeb67da93d367e4ece9bf0bf4b2498339df2a54038e2543d9f7d64e8d04c0e0":
        raise ValueError("Baseline archive changed")
    with zipfile.ZipFile(ARCHIVE) as z:
        manifest=json.loads(z.read("manifest.json"))
        if base.sha256(Path(base.__file__))!=manifest["files"]["motion_dense/run_dense.py"]:
            raise ValueError("Baseline functions changed")
        groups=defaultdict(list)
        for r in csv.DictReader(io.StringIO(z.read("motion_dense/results/scores.csv").decode())):
            groups[r["video_id"]].append(r)
        audit=json.loads(z.read("video_timing_audit.json"))["videos"]
    return groups,manifest["external_videos_sha256"],audit


def run(job):
    v,rows,digest,kind=job
    start=time.perf_counter()
    path=base.source(base.VIDEOS,v)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest[path.name]:
            raise ValueError(path)
    cap=base.capture(path)
    fps=float(rows[0]["fps"])
    if abs(cap.get(base.cv.CAP_PROP_FPS)-fps)>.001:
        raise ValueError(v)
    lags={m:int(fps*s+.5) for m,s in NEW.items()}
    hist=deque(maxlen=lags["s10"])
    results=[]
    try:
        for n,r in enumerate(rows,1):
            ok,frame=cap.read()
            if not ok or n!=int(r["frame_id"]) or frame.shape[:2]!=(int(r["height"]),int(r["width"])):
                raise ValueError((v,n))
            gray=base.prepare(frame)
            row=dict(video_id=v,frame_id=n,smoke_gt=r["smoke_gt"],fps=fps,pixels=gray.size,
                     full_history=int(n>lags["s10"]),capture_speed=kind)
            cache={}
            for m in ALL:
                if m in ("adj","s3"):
                    k="diff1" if m=="adj" else "diff3s"
                    px=int(r[k+"_px"])
                    ref=r["prev_id" if m=="adj" else "lag_id"]
                else:
                    offset=min(n-1,lags[m])
                    ref=n-offset if offset else ""
                    if offset not in cache:
                        cache[offset]=base.peak(base.difference(gray,hist[-offset]))[0] if offset else 0
                    px=cache[offset]
                row[m+"_ref"]=ref
                row[m+"_px"]=px
                row[m+"_keep"]=int(n==1 or px*2000>=gray.size)
            results.append(row)
            hist.append(gray)
        if cap.read()[0]:
            raise ValueError("Extra frames "+v)
    finally:
        cap.release()
    elapsed=time.perf_counter()-start
    print(v,len(results),round(elapsed,1),flush=True)
    return results,dict(video_id=v,frames=len(results),fps=fps,seconds=elapsed,
                        capture_speed=kind,**lags)


if __name__=="__main__":
    base.cv.setNumThreads(1)
    groups,digests,audit=frozen()
    jobs=[(v,rows,digests,audit[v]["capture_speed"]) for v,rows in groups.items()]
    jobs.sort(key=lambda x:-len(x[1])*int(x[1][0]["width"])*int(x[1][0]["height"]))
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=7) as pool:
        runs=list(pool.map(run,jobs))
    merged=[r for rows,_ in runs for r in rows]
    if len(merged)!=35566:
        raise ValueError("Unexpected count")
    base.write_csv(ROOT/"scores.csv",merged)
    base.write_csv(ROOT/"lags.csv",[meta for _,meta in runs])
    info=dict(elapsed_s=time.perf_counter()-start,opencv=base.cv.__version__,
              source_sha256=base.sha256(ARCHIVE),script_sha256=base.sha256(Path(__file__)),
              workers=7,frames=len(merged),new=NEW)
    (ROOT/"run.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print(info)
