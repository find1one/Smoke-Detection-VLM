"""Independent integrity checks and a short, serial timing check on matching frames."""
import argparse
from collections import deque
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from run_dense import (HERE, METHODS, TRUTH, VIDEOS, FLOW_ARGS, cv, np, background, capture,
                       difference, displacement, peak, prepare, read_csv, source, write_csv)


def require(ok, subject):
    if not ok:
        raise ValueError(subject)


def verify(out):
    truth = read_csv(TRUTH)
    data = read_csv(out / "scores.csv")
    require(len(data) == len(truth) == 35566, "length")
    by_video = {}
    for r,t in zip(data, truth, strict=True):
        v, n = r["video_id"], int(r["frame_id"])
        require((v,str(n-1),r["smoke_gt"]) == (t["video_id"],t["frame_idx"],t["smoke"]), (v,n))
        seq = by_video.setdefault(v, [])
        require(n == len(seq)+1 and int(r["first"]) == (n == 1), (v,n))
        if n > 1:
            require(int(r["prev_id"]) == n-1 and int(r["lag_id"]) ==
                    max(1, n-round(3*float(r["fps"]))), (v,n))
        for m in METHODS:
            keep = n==1 or 2000*int(r[m+"_px"]) >= int(r["width"])*int(r["height"])
            require(int(r[m+"_keep"]) == keep, (v,n,m))
        seq.append(r)
    for r in read_csv(out / "metrics.csv"):
        if r["group"] != "all":
            continue
        k = r["method"] + "_keep"
        good = [s for s in data if s["smoke_gt"]=="1"]
        bad = [s for s in data if s["smoke_gt"]=="0"]
        tp = sum(int(s[k]) for s in good)
        fp = sum(int(s[k]) for s in bad)
        require([int(r[x]) for x in ("TP","FN","FP","TN","keep","scored")] ==
                [tp,28580-tp,fp,6801-fp,sum(int(s[k]) for s in data),35381], k)
    cases = read_csv(out / "cases.csv")
    for r in cases:
        folder = out / "cases" / (r["video_id"] + "_" + r["frame_id"])
        for name in (*METHODS, "current", "previous_gray", "lag_gray"):
            img = cv.imdecode(np.fromfile(folder/(name+".png"), np.uint8), cv.IMREAD_UNCHANGED)
            require(img.shape[:2] == (int(r["height"]),int(r["width"])), folder/name)
            if name in METHODS:
                # A separate connected-component implementation with a pixel histogram.
                _, ids = cv.connectedComponents(img, connectivity=8)
                maximum = int(np.bincount(ids.ravel())[1:].max(initial=0))
                require(maximum == int(r[name+"_px"]), folder/name)
        old = HERE.parent / "motion_pilot" / "cases" / folder.name / "current.png"
        if old.is_file():
            original = cv.imdecode(np.fromfile(old, np.uint8), cv.IMREAD_COLOR)
            native = cv.imdecode(np.fromfile(folder/"current.png", np.uint8), cv.IMREAD_COLOR)
            require(np.array_equal(original,native), folder)
    print(f"Verified {len(data)} labels and frame keys, all decisions and {len(cases)*4} masks")
    return by_video


def benchmark(out, videos, by_video):
    # 12 targets per clip, enough history for 3 playback seconds. Warm up on frame lag+1.
    gpu = json.loads((out/"timing.json").read_text(encoding="utf-8"))["runs"]
    gpu = any(r["device"] != "CPU" for r in gpu)
    cv.ocl.setUseOpenCL(gpu)
    if gpu:
        require(cv.ocl.useOpenCL(), "OpenCL needed to replay flow")
    rows = []
    for v, seq in by_video.items():
        cap = capture(source(videos, v))
        lag = round(float(seq[0]["fps"])*3)
        hist = deque(maxlen=lag)
        model = background()
        accelerated = cv.FarnebackOpticalFlow_create(*FLOW_ARGS)
        host = cv.FarnebackOpticalFlow_create(*FLOW_ARGS)
        last = None
        try:
            for n in range(1,lag+14):
                ok, frame = cap.read()
                require(ok, (v,n))
                gray = prepare(frame)
                if n <= lag:
                    model.apply(gray)
                    hist.append(gray)
                    continue
                if last is None:
                    last = cv.UMat(hist[-1]) if gpu else hist[-1]
                row = {"video_id":v,"frame_id":n}
                for m in (*METHODS,"flow_cpu"):
                    start = perf_counter()
                    if m == "flow_cpu":
                        mask = displacement(host, gray, hist[-1], False)
                    elif m == "flow":
                        buf = cv.UMat(gray) if gpu else gray
                        mask = displacement(accelerated, buf, last, gpu)
                        last = buf
                    elif m == "mog2":
                        mask = model.apply(gray)
                    else:
                        mask = difference(gray, hist[-1] if m=="diff1" else hist[0])
                    px, _ = peak(mask)
                    row[m+"_ms"] = (perf_counter()-start)*1000
                    if m == "flow_cpu":
                        row["cpu_flow_px"] = px
                        row["cpu_flow_agrees"] = int((px*2000 >= gray.size) ==
                                                     bool(int(seq[n-1]["flow_keep"])))
                    else:
                        require(px == int(seq[n-1][m+"_px"]), (v,n,m,px,seq[n-1][m+"_px"]))
                if n > lag+1:
                    rows.append(row)
                hist.append(gray)
        finally:
            cap.release()
    write_csv(out/"serial_check.csv", rows)
    print(len(rows), "timed frames; CPU flow decisions agreeing with production:",
          sum(r["cpu_flow_agrees"] for r in rows))
    for m in (*METHODS, "flow_cpu"):
        print(m, "median ms:", round(median(r[m+"_ms"] for r in rows),4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE/"results")
    parser.add_argument("--videos", type=Path, default=VIDEOS)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    groups = verify(args.out)
    if args.benchmark:
        benchmark(args.out, args.videos, groups)
