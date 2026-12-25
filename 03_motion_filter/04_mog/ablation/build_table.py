"""Rebuild the compact replay table from the three return packages and repository. Python 3.10+."""
import argparse
import csv
import gzip
import io
import math
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent

def require(cond, msg):
    if not cond:
        raise ValueError(msg)

def rows(p):
    if p.is_file() and p.suffix == ".zip":
        with ZipFile(p) as z, z.open("frames.csv") as f, io.TextIOWrapper(f, encoding="utf-8-sig", newline="") as text:
            yield from csv.DictReader(text)
    else:
        with (p/"frames.csv" if p.is_dir() else p).open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)

def table(p, video="video_id", frame="frame_id", plus=0):
    data = {}
    for r in rows(p):
        k = (r[video], int(r[frame])+plus)
        require(k not in data, f"Duplicate key {k} in {p.name}")
        data[k] = r
    return data

def build(repo, runs):
    motion = repo/"03_motion_filter"
    interval = motion/"02_interval_diff"
    models = repo/"02_model_comparison"
    data = [table(p) for p in runs]
    ref = table(motion/"comparison/motion_dense/results/scores.csv")
    d = table(interval/"motion_threshold20/scores.csv")
    videos = sorted({v for v,_ in ref})
    r = {}
    for v in videos:
        sub = table(interval/"motion_hybrid11"/(v+".csv"),"video","frame")
        require(all(k[0]==v for k in sub), "R video IDs differ")
        r.update(sub)
    q = table(models/"qwen_dense/predictions.csv","video","frame")
    y = table(models/"yolo_baseline/results/yolo_dense_predictions.csv",frame="frame_idx",plus=1)
    require(len(ref)==35566 and len(videos)==11 and all(t.keys()==ref.keys() for t in [*data,d,r,q,y]),"Frame keys differ")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["video","frame","fps","gt","width","height",*[f"M{i}" for i in range(6)],"D","R","Qwen","YOLO"])
    for k in sorted(ref):
        v,n = k
        x = ref[k]
        base = data[0][k]
        w,h,gt = int(x["width"]),int(x["height"]),x["smoke_gt"]
        pixels=w*h
        require(gt==d[k]["smoke_gt"]==r[k]["gt"] and pixels==int(d[k]["pixels"])==int(r[k]["pixels"]),k)
        require(int(base["M0_keep"])==int(x["mog2_keep"]) and (n==1 or int(base["M0_peak_px"])==int(float(x["mog2_px"]))),k)
        peaks=[]
        for j,t in enumerate(data):
            f=t[k]
            require((int(f["frame_idx"]), f["smoke_gt"],int(f["width"]),int(f["height"]),float(f["fps"]),int(f["first"]))==
                    (n-1,gt,w,h,float(x["fps"]),int(n==1)),k)
            if j:
                a=float(f["learning_rate_arg"])
                require(math.isclose(a,-1 if n<=30 else (1/600 if j==1 else 0)),k)
            for i in range(2):
                m=f"M{2*j+i}"
                require(f[f"M{i}_keep"]==base[f"M{i}_keep"],k)
                if j and n<=30:
                    for key in ("raw_px","clean_px","peak_px","keep"):
                        require(f[m+"_"+key]==base[f"M{i}_"+key],k)
                peak=int(f[m+"_peak_px"])
                require(0<=peak<=pixels and int(f[m+"_keep"])==int(n==1 or peak*2000>=pixels),k)
                peaks.append(peak)
        D=int(n==1 or int(d[k]["sum5_10"])*100000>=19*pixels)
        R=int(n==1 or int(r[k]["area"])*100000>=4*pixels)
        require(R==int(r[k]["hybrid"]),k)
        conf=float(y[k]["smoke_max_conf"])
        require(q[k]["status"]=="ok" and q[k]["pred_smoke"] in ("0","1") and math.isfinite(conf),k)
        writer.writerow([v,n,x["fps"],gt,w,h,*peaks,D,R,q[k]["pred_smoke"],int(conf>=0.25)])
    return buf.getvalue().encode("utf-8")

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--runs",nargs=3,type=Path,required=True,metavar=("M01","M23","M45"))
    ap.add_argument("--out",type=Path,help="New .csv.gz path. Without this flag compare against the archived table.")
    a=ap.parse_args()
    body=build(a.repo,a.runs)
    if a.out:
        with a.out.open("xb") as f:
            f.write(gzip.compress(body,mtime=0))
    else:
        require(body==gzip.decompress((ROOT/"archive/frames.csv.gz").read_bytes()),"Replay table differs")
    print("PASS - 35566 frames aligned, baseline and warm-up verified")
