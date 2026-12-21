"""Trace losses under the original adjacent-frame rule, without changing the baseline."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv, io, zipfile, hashlib, json
import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "archive/motion_dense_2026-12-17_v1.zip"
VIDEOS = HERE.parent.parents[3] / "0sp/FirstSelectedvideos.2/FirstSelectedvideos"


def biggest(mask):
    if not cv.countNonZero(mask):
        return 0
    _, _, stats, _ = cv.connectedComponentsWithStatsWithAlgorithm(mask, 8, cv.CV_32S, cv.CCL_GRANA)
    return int(stats[1:, cv.CC_STAT_AREA].max())


def trace(item):
    name, digest, rows = item
    path = VIDEOS / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(name)
    cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    prev = None
    result = []
    try:
        for n,r in enumerate(rows, 1):
            ok, frame = cap.read()
            if not ok or n != int(r["frame_id"]):
                raise ValueError((name,n))
            gray = cv.GaussianBlur(cv.cvtColor(frame,cv.COLOR_BGR2GRAY),(5,5),0)
            before = after = count = maximum = 0
            if prev is not None:
                delta = cv.absdiff(gray,prev)
                maximum = int(delta.max())
                raw = cv.threshold(delta,12,255,cv.THRESH_BINARY)[1]
                count = cv.countNonZero(raw)
                before = biggest(raw)
                after = biggest(cv.morphologyEx(raw,cv.MORPH_OPEN,np.ones((3,3),np.uint8)))
            prev = gray
            minimum = (gray.size+1999)//2000
            if after != int(r["diff1_px"]) or int(n==1 or after>=minimum) != int(r["diff1_keep"]):
                raise ValueError((name,n,after))
            stage = ("first" if n==1 else "kept" if after>=minimum else
                     "no_pixel" if count==0 else "removed" if after==0 else "too_small")
            result.append(dict(video_id=path.stem,frame_id=n,smoke_gt=r["smoke_gt"],
                               max_delta=maximum,changed_pixels=count,before_px=before,
                               after_px=after,minimum_px=minimum,stage=stage))
        if cap.read()[0]:
            raise ValueError(name)
    finally:
        cap.release()
    print(name,len(result),flush=True)
    return result


if __name__=="__main__":
    cv.setNumThreads(1)
    with zipfile.ZipFile(ARCHIVE) as z:
        manifest=json.loads(z.read("manifest.json"))
        scores=list(csv.DictReader(io.StringIO(z.read("motion_dense/results/scores.csv").decode())))
    jobs=[(v,d,[r for r in scores if r["video_id"]==Path(v).stem])
          for v,d in sorted(manifest["external_videos_sha256"].items())]
    with ThreadPoolExecutor(max_workers=5) as pool:
        details=[r for group in pool.map(trace,jobs) for r in group]
    if len(details)!=35566:
        raise ValueError("Missing frames")
    with (HERE/"stages.csv").open("w",newline="",encoding="utf-8") as out:
        w=csv.DictWriter(out,fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)
