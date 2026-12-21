"""Compare motion triggers on the v6 smoke sample, preserving the Qwen frame keys."""

import argparse
from collections import Counter, defaultdict, deque
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
EXP = HERE.parent
VIDEOS = EXP.parents[3] / "0sp/FirstSelectedvideos.2/FirstSelectedvideos"
TRUTH = EXP / "eval_from_dense_v6/gt_v6_from_dense.csv"
QWEN = EXP / "prompt_rescore_v5/results/v2-A_aligned.csv"
METHODS = ("diff1", "diff3", "mog2")
AREA = 0.0005
KERNEL = np.ones((3, 3), dtype=np.uint8)
# Chosen after the first comparison for illustration. No label enters the trigger.
EXAMPLES = {("fire22", 651), ("fire20", 3520), ("fire23", 1401),
            ("fire23", 5076), ("fire28", 3676), ("fire22", 1326)}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inputs():
    truth = read_csv(TRUTH)
    qwen = read_csv(QWEN)
    key = lambda r: (r["video_id"], int(r["frame_id"]))
    pred = {key(r): int(r["pred_smoke"]) for r in qwen}
    if not (len(qwen) == len(pred) == len(truth) == len(set(map(key, truth))) == 2547
            and set(pred) == set(map(key, truth)) and set(pred.values()) == {0, 1}):
        raise ValueError("Invalid or unmatched v6 / Qwen keys")
    dense = read_csv(EXP / "dense_labeling/gt_dense_draft.csv")
    dense_gt = {(r["video_id"], int(r["frame_idx"]) + 1): r["smoke"] for r in dense}
    counts = Counter(v for v, n in dense_gt)
    if len(dense_gt) != 35566 or len(counts) != 11:
        raise ValueError("Unexpected dense reference")
    groups = defaultdict(dict)
    for r in truth:
        v, n = key(r)
        if r["smoke_gt"] != dense_gt[v, n] or r["smoke_gt"] not in ("0", "1", "U"):
            raise ValueError(f"Label mismatch at {v} {n}")
        groups[v][n] = (r["smoke_gt"], pred[v, n])
    return groups, counts


def peak(mask):
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    count, _, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    pixels = int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0
    return pixels / cleaned.size, cleaned


def frames(path, samples, expected):
    """Decode in frame order. Advance every background model only at sample points."""
    cap = cv2.VideoCapture(str(path))
    history = deque(maxlen=3)
    model = cv2.createBackgroundSubtractorMOG2(history=60, varThreshold=16, detectShadows=False)
    n = 0
    try:
        if not cap.isOpened() or 1 not in samples:
            raise ValueError(f"Missing input/first sample for {path}")
        while cap.grab():
            n += 1
            if n not in samples:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Decode failed at {path} {n}")
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (320, round(h * 320 / w)), interpolation=cv2.INTER_AREA)
            gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            masks = {"mog2": model.apply(gray)}
            if history:
                for name, idx in (("diff1", -1), ("diff3", 0)):
                    diff = cv2.absdiff(gray, history[idx][1])
                    masks[name] = cv2.threshold(diff, 12, 255, cv2.THRESH_BINARY)[1]
            else:
                # The first sample is sent for review by policy, never a motion detection.
                masks = {name: np.zeros_like(gray) for name in METHODS}
            gt, q = samples[n]
            row = dict(video_id=path.stem, frame_id=n, smoke_gt=gt, qwen_v2a=q,
                       first=int(n == 1), prev_id=history[-1][0] if history else "",
                       lag3_id=history[0][0] if history else "")
            for name in METHODS:
                row[name], masks[name] = peak(masks[name])
                row[name + "_keep"] = int(n == 1 or row[name] >= AREA)
            yield row, frame, masks
            history.append((n, gray))
    finally:
        cap.release()
    if n != expected:
        raise ValueError(f"{path} decoded {n}, expected {expected}")


def score(rows, method, threshold, video="all", policy="first_pass"):
    keep = [bool(r["first"] or r[method] >= threshold) for r in rows]
    counts = Counter()
    lost = removed_fp = 0
    for r, trigger in zip(rows, keep):
        gt = r["smoke_gt"]
        if gt == "U":
            continue
        counts[("TP" if trigger else "FN") if gt == "1" else ("FP" if trigger else "TN")] += 1
        if not trigger and r["qwen_v2a"]:
            lost += gt == "1"
            removed_fp += gt == "0"
    tp, tn, fp, fn = (counts[k] for k in ("TP", "TN", "FP", "FN"))
    return dict(video_id=video, policy=policy, method=method, area_fraction=threshold,
                samples=len(rows), keep=sum(keep), skipped=len(rows)-sum(keep),
                scored=tp+tn+fp+fn, TP=tp, TN=tn, FP=fp, FN=fn,
                recall=tp/(tp+fn) if tp+fn else "", fpr=fp/(fp+tn) if fp+tn else "",
                lost_qwen_tp=lost, removed_qwen_fp=removed_fp)


def save_case(row, previous, frame, masks):
    folder = HERE / "cases" / f"{row['video_id']}_{row['frame_id']}"
    folder.mkdir(exist_ok=True, parents=True)
    for name, picture in (("previous", previous), ("current", frame), *masks.items()):
        # Store decoded samples and the exact binary arrays used by peak().
        ok, encoded = cv2.imencode(".png", picture)
        if not ok:
            raise RuntimeError(f"Cannot encode {folder}/{name}")
        (folder / (name + ".png")).write_bytes(encoded.tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, default=VIDEOS)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    groups, counts = inputs()
    all_rows, metrics, comparison = [], [], []
    start = perf_counter()
    for video, samples in groups.items():
        paths = [p for p in args.videos.glob(video + ".*") if p.suffix.lower() in (".avi", ".mp4")]
        if len(paths) != 1 or paths[0].stem != video:
            raise ValueError(f"Expected one source file for {video}")
        rows, previous = [], None
        for r, frame, masks in frames(paths[0], samples, counts[video]):
            if (video, r["frame_id"]) in EXAMPLES:
                save_case(r, previous, frame, masks)
            previous = frame
            rows.append(r)
        if len(rows) != len(samples):
            raise ValueError(f"{video} missing samples")
        all_rows.extend(rows)
        metrics.extend(score(rows, m, AREA, video) for m in METHODS)
        print(video, len(rows), flush=True)
    for method in METHODS:
        first_pass = score(all_rows, method, AREA)
        metrics.append(first_pass)
        print(first_pass)
        metrics.append(score([r for r in all_rows if not r["first"]], method, AREA,
                             policy="exclude_first"))
        # Retrospective matched call budgets, set from scores alone. Keep all ties.
        scores = sorted((r[method] for r in all_rows if not r["first"]), reverse=True)
        for fraction in (0.20, 0.30, 0.40):
            cutoff = scores[round(len(all_rows) * fraction) - len(groups) - 1]
            comparison.append(score(all_rows, method, cutoff, policy=f"budget_{fraction:.0%}"))
        comparison.append(score(all_rows, method, min(s for s in scores if s > 0),
                                policy="any_nonzero"))
    write_csv(HERE / "scores.csv", all_rows)
    write_csv(HERE / "metrics.csv", metrics)
    write_csv(HERE / "budgets.csv", comparison)
    print("OpenCV", cv2.__version__, "batch seconds", round(perf_counter() - start, 2))


if __name__ == "__main__":
    main()
