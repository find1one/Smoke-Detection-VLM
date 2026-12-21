"""Native resolution motion screening on every decoded frame in the frozen cohort."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

os.environ.setdefault("OPENCV_OPENCL_CACHE_ENABLE", "0")
import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
VIDEOS = Path(os.environ.get("SMOKE_VIDEOS", str(EXP / "videos")))
TRUTH = EXP / "dense_labeling/gt_dense_draft.csv"
AUDIT = EXP / "video_timing_audit.json"
SAMPLES = EXP / "eval_from_dense_v6/gt_v6_from_dense.csv"
METHODS = ("diff1", "diff3s", "mog2", "flow")
AREA = .0005
KERNEL = np.ones((3, 3), np.uint8)
FLOW_ARGS = (3, .5, False, 15, 3, 5, 1.2, 0)
FLOW_THRESHOLD = .5
EXAMPLES = {"fire22": [651, 1326], "fire20": [3520], "fire23": [1401, 5076],
            "fire28": [3676], "Fire8": [2791], "Fire1": [804]}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference():
    audit = json.loads(AUDIT.read_text(encoding="utf-8-sig"))["videos"]
    truth = {}
    for r in read_csv(TRUTH):
        seq = truth.setdefault(r["video_id"], [])
        if int(r["frame_idx"]) != len(seq) or r["needs_review"] != "False":
            raise ValueError(r)
        seq.append(r["smoke"])
    if len(truth) != 11 or Counter(x for s in truth.values() for x in s) != {"1":28580, "0":6801, "U":185}:
        raise ValueError("Unexpected cohort or smoke labels")
    for v, seq in truth.items():
        if len(seq) != audit[v]["decoded_frames"]:
            raise ValueError(v)
    sampled = read_csv(SAMPLES)
    keys = {(r["video_id"], int(r["frame_id"])) for r in sampled}
    if len(keys) != len(sampled) or len(keys) != 2547:
        raise ValueError("Unexpected sample keys")
    for r in sampled:
        if truth[r["video_id"]][int(r["frame_id"])-1] != r["smoke_gt"]:
            raise ValueError(r)
    return truth, audit, keys


def peak(mask):
    clean = cv.morphologyEx(mask, cv.MORPH_OPEN, KERNEL)
    if not cv.countNonZero(clean):
        return 0, clean
    count, _, stats, _ = cv.connectedComponentsWithStatsWithAlgorithm(
        clean, 8, cv.CV_32S, cv.CCL_GRANA)
    return int(stats[1:count, cv.CC_STAT_AREA].max()), clean


def difference(gray, old):
    return cv.threshold(cv.absdiff(gray, old), 12, 255, cv.THRESH_BINARY)[1]


def background():
    return cv.createBackgroundSubtractorMOG2(history=60, varThreshold=16, detectShadows=False)


def displacement(engine, current, previous, gpu):
    # Backward flow places the vector at the CURRENT pixel. Only its magnitude is used.
    vectors = engine.calc(current, previous, None)
    mask = cv.compare(cv.magnitude(*cv.split(vectors)), FLOW_THRESHOLD, cv.CMP_GT)
    return mask.get() if gpu else mask


def save_image(target, data):
    target.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv.imencode(".png", data)
    if not ok:
        raise OSError(target)
    target.write_bytes(buf.tobytes())


def source(root, video):
    paths = [p for p in root.glob(video + ".*") if p.suffix.lower() in (".avi", ".mp4")]
    if len(paths) != 1 or paths[0].stem != video:
        raise ValueError(f"Expected one exact match for {video}")
    return paths[0]


def capture(path):
    cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened():
        raise OSError(path)
    return cap


def prepare(frame):
    return cv.GaussianBlur(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), (5, 5), 0)


def run_video(path, expected, fps, cases, mode, out, gpu):
    v = path.stem
    is_flow = mode == "flow"
    cv.ocl.setUseOpenCL(gpu and is_flow)
    if is_flow and gpu and not cv.ocl.useOpenCL():
        raise RuntimeError("OpenCL unavailable. Use --cpu-flow for CPU instead.")
    device = cv.ocl.Device_getDefault().name() if is_flow and gpu else "CPU"
    methods = METHODS[3:] if is_flow else METHODS[:3]
    start = perf_counter()
    cap = capture(path)
    if abs(cap.get(cv.CAP_PROP_FPS) - fps) > .001:
        raise ValueError(f"Frame rate mismatch for {v}")
    lag = round(3 * fps)
    hist = deque(maxlen=lag)
    model = None if is_flow else background()
    engine = cv.FarnebackOpticalFlow_create(*FLOW_ARGS) if is_flow else None
    prev = None
    rows, seconds = [], Counter()
    w = h = 0
    try:
        for n in range(1, expected+1):
            t = perf_counter()
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing {v} frame {n}")
            if n == 1:
                h, w = frame.shape[:2]
            if (h, w) != frame.shape[:2]:
                raise ValueError(f"Resolution changed for {v} frame {n}")
            gray = prepare(frame)
            seconds["decode_gray_blur"] += perf_counter() - t
            row = dict(frame_id=n)
            folder = out / "cases" / f"{v}_{n}"
            if n in cases and not is_flow:
                save_image(folder / "current.png", frame)
                if hist:
                    save_image(folder / "previous_gray.png", hist[-1])
                    save_image(folder / "lag_gray.png", hist[0])
            for m in methods:
                t = perf_counter()
                if m == "flow":
                    current = cv.UMat(gray) if gpu else gray
                    if prev is not None:
                        mask = displacement(engine, current, prev, gpu)
                    prev = current
                elif m == "mog2":
                    mask = model.apply(gray)
                elif hist:
                    mask = difference(gray, hist[-1] if m == "diff1" else hist[0])
                if n == 1:
                    mask = np.zeros_like(gray)
                pixels, clean = peak(mask)
                seconds[m] += perf_counter() - t
                row[m] = pixels
                if n in cases:
                    save_image(folder / (m + ".png"), clean)
            rows.append(row)
            if not is_flow:
                hist.append(gray)
            if n % 2000 == 0 or n == expected:
                print(f"{mode} {v} {n}/{expected} {perf_counter()-start:.1f}s", flush=True)
        if cap.read()[0]:
            raise ValueError(f"Extra decoded frames for {v}")
    finally:
        cap.release()
    write_csv(out / "parts" / f"{v}_{mode}.csv", rows)
    info = dict(video_id=v, mode=mode, device=device, width=w, height=h, frames=len(rows),
                fps=fps, lag_frames=lag, seconds=dict(seconds), elapsed_s=perf_counter()-start)
    (out / "parts" / f"{v}_{mode}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, default=VIDEOS)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--cpu-flow", action="store_true")
    parser.add_argument("--workers", type=int, default=4, help="Parallel videos for differences and MOG2")
    args = parser.parse_args()
    cv.setNumThreads(1)
    truth, audit, _ = reference()
    out = args.out
    (out / "parts").mkdir(exist_ok=True, parents=True)
    config = dict(python=platform.python_version(), opencv=cv.__version__, numpy=np.__version__,
                  cv_threads=1, workers=args.workers, area=AREA, native_pixels=True,
                  flow_args=FLOW_ARGS, flow_threshold_px=FLOW_THRESHOLD, diff_threshold=12,
                  lag_playback_s=3, mog_history_frames=60, mog_var_threshold=16, shadows=False,
                  input_sha256={p.name:sha256(p) for p in (TRUTH, SAMPLES, AUDIT, Path(__file__))})
    tasks = []
    for v, seq in truth.items():
        cases = set(EXAMPLES.get(v, []))
        if seq[0] == "0" and "1" in seq:
            cases.add(seq.index("1") + 1)
        tasks.append((source(args.videos, v), len(seq), audit[v]["playback_fps"], cases))
    start = perf_counter()
    # Different video streams can run concurrently. Do not split any background history.
    with ThreadPoolExecutor(max_workers=args.workers) as cpu, ThreadPoolExecutor(max_workers=1) as flow:
        jobs = []
        for entry in sorted(tasks, key=lambda t: -t[1] * (8 if t[0].suffix.lower()==".mp4" else 1)):
            jobs.append(cpu.submit(run_video, *entry, "cpu", out, False))
            jobs.append(flow.submit(run_video, *entry, "flow", out, not args.cpu_flow))
        records = [f.result() for f in as_completed(jobs)]
    config["elapsed_s"] = perf_counter() - start
    config["runs"] = sorted(records, key=lambda x:(x["video_id"],x["mode"]))
    (out / "timing.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Decoded and scored {sum(map(len, truth.values()))} frames x 4 in {config['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
