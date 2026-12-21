"""Rejoin the two passes, validate all frame IDs, and score frozen smoke labels."""
import argparse
from collections import Counter
from itertools import takewhile
import json
from pathlib import Path

from run_dense import (AREA, HERE, METHODS, TRUTH, SAMPLES, AUDIT, EXAMPLES,
                       read_csv, reference, sha256, write_csv)


def join(out, timing):
    truth, audit, samples = reference()
    for path in (TRUTH, SAMPLES, AUDIT):
        if timing["input_sha256"][path.name] != sha256(path):
            raise ValueError(f"Input changed: {path}")
    records = {(r["video_id"], r["mode"]):r for r in timing["runs"]}
    if len(records) != len(timing["runs"]) or len(records) != 2 * len(truth):
        raise ValueError("Incomplete run")
    by_video = {}
    for v, labels in truth.items():
        cpu, flow = [records[v, m] for m in ("cpu", "flow")]
        for k in ("width", "height", "frames", "fps", "lag_frames"):
            if cpu[k] != flow[k]:
                raise ValueError((v, k))
        if cpu["frames"] != len(labels) or cpu["fps"] != audit[v]["playback_fps"]:
            raise ValueError(v)
        a, b = [read_csv(out / "parts" / f"{v}_{mode}.csv") for mode in ("cpu", "flow")]
        w, h = cpu["width"], cpu["height"]
        rows = []
        for n, (label, u, f) in enumerate(zip(labels, a, b, strict=True), 1):
            if n != int(u["frame_id"]) or n != int(f["frame_id"]):
                raise ValueError((v, n))
            row = dict(video_id=v, frame_idx=n-1, frame_id=n, width=w, height=h,
                       fps=cpu["fps"], smoke_gt=label, first=int(n == 1),
                       sampled=int((v, n) in samples), prev_id=n-1 if n>1 else "",
                       lag_id=max(1, n-cpu["lag_frames"]) if n>1 else "")
            for m in METHODS:
                pixels = int((u if m in u else f)[m])
                if not 0 <= pixels <= w*h or (n == 1 and pixels != 0):
                    raise ValueError((v, n, m))
                row[m+"_px"] = pixels
                row[m] = pixels/(w*h)
                row[m+"_keep"] = int(n == 1 or row[m] >= AREA)
            rows.append(row)
        by_video[v] = rows
    return by_video


def ratio(a, b):
    return a/b if b else ""


def metrics(rows, method, group, video="all"):
    counts = Counter((r["smoke_gt"], r[method+"_keep"]) for r in rows)
    tp, fn = counts["1", 1], counts["1", 0]
    tn, fp = counts["0", 0], counts["0", 1]
    keep = tp+fp+counts["U", 1]
    return dict(group=group, video_id=video, method=method, frames=len(rows), keep=keep,
                keep_rate=keep/len(rows), scored=tp+fn+tn+fp, TP=tp, TN=tn, FP=fp, FN=fn,
                unknown_keep=counts["U", 1], unknown_skip=counts["U", 0],
                recall=ratio(tp, tp+fn), fpr=ratio(fp, fp+tn),
                precision=ratio(tp, tp+fp), f1=ratio(2*tp, 2*tp+fp+fn),
                positive_zero_area=sum(r["smoke_gt"]=="1" and not r["first"] and r[method]==0 for r in rows))


def onset(v, rows):
    # Only the first positive run for clips that begin with a confirmed negative.
    if rows[0]["smoke_gt"] != "0":
        return []
    i = next(i for i,r in enumerate(rows) if r["smoke_gt"] == "1")
    event = list(takewhile(lambda r:r["smoke_gt"]=="1", rows[i:]))
    result = []
    for m in METHODS:
        hit = next((r["frame_id"] for r in event if r[m+"_keep"]), None)
        result.append(dict(video_id=v, method=m, first_positive=i+1,
                           last_contiguous_positive=event[-1]["frame_id"], first_sent=hit or "",
                           missed_frames=hit-i-1 if hit else len(event),
                           hit_first_frame=event[0][m+"_keep"],
                           hit_first_playback_second=int(any(r[m+"_keep"] for r in event[:round(rows[0]["fps"])]))))
    return result


def matched(rows, m, budget):
    # Use ALL tied scores proportionally, including zeros. No label-dependent tie break.
    initial = [r for r in rows if r["first"]]
    others = [r for r in rows if not r["first"]]
    if m == "random":
        above, tied, cutoff = initial, others, ""
    else:
        cutoff = sorted((r[m] for r in others), reverse=True)[budget-len(initial)-1]
        above = initial + [r for r in others if r[m] > cutoff]
        tied = [r for r in others if r[m] == cutoff]
    fraction = (budget-len(above))/len(tied)
    expected = Counter(r["smoke_gt"] for r in above)
    for k, n in Counter(r["smoke_gt"] for r in tied).items():
        expected[k] += n * fraction
    if abs(sum(expected.values()) - budget) > 1e-6 or not 0 < fraction <= 1:
        raise ValueError(m)
    return dict(method=m, budget=budget, cutoff=cutoff, above_incl_first=len(above),
                tied=len(tied), take_from_ties=budget-len(above), expected_TP=expected["1"],
                expected_FP=expected["0"], expected_unknown=expected["U"],
                expected_recall=ratio(expected["1"],sum(r["smoke_gt"]=="1" for r in rows)),
                expected_fpr=ratio(expected["0"],sum(r["smoke_gt"]=="0" for r in rows)))


def matched_per_video(by_video):
    """Limit each clip separately so a method cannot spend its whole quota on a few cameras."""
    rows = []
    for fraction in (.2, .3, .4):
        for m in (*METHODS, "random"):
            parts = [dict(video_id=v, fraction=fraction, **matched(group, m, round(len(group)*fraction)))
                     for v,group in by_video.items()]
            total = {key:sum(p[key] for p in parts)
                     for key in ("budget", "expected_TP", "expected_FP", "expected_unknown")}
            rows.append(dict(video_id="all", fraction=fraction, method=m, **total, cutoff="",
                             above_incl_first="", tied="", take_from_ties="",
                             expected_recall=total["expected_TP"]/28580,
                             expected_fpr=total["expected_FP"]/6801))
            rows.extend(parts)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results")
    out = parser.parse_args().out
    timing = json.loads((out / "timing.json").read_text(encoding="utf-8"))
    by_video = join(out, timing)
    all_rows = [r for group in by_video.values() for r in group]
    subsets = {"all": all_rows,
               "exclude_first": [r for r in all_rows if not r["first"]],
               "sampled_after_dense": [r for r in all_rows if r["sampled"]],
               "backlight": by_video["Fire8"][2491:]}
    summary = [metrics(rows, m, g, "Fire8" if g=="backlight" else "all")
               for g,rows in subsets.items() for m in METHODS]
    summary += [metrics(rows, m, "video", v) for v,rows in by_video.items() for m in METHODS]
    first = [item for v, group in by_video.items() for item in onset(v, group)]
    cases = {(r["video_id"], r["first_positive"]) for r in first}
    cases.update((v,n) for v,ids in EXAMPLES.items() for n in ids)
    write_csv(out / "scores.csv", all_rows)
    write_csv(out / "metrics.csv", summary)
    write_csv(out / "first_positive.csv", first)
    examples = [by_video[v][n-1] for v,n in sorted(cases)]
    write_csv(out / "cases.csv", examples)
    content = {"cases": examples, "metrics": [r for r in summary if r["group"] in ("all","video")]}
    template = (HERE/"inspect.template.html").read_text(encoding="utf-8")
    (out/"inspect.html").write_text(template.replace("__RECORDS__", json.dumps(content)), encoding="utf-8")
    equal = [matched(all_rows, m, round(len(all_rows)*fraction))
             for fraction in (.2,.3,.4) for m in (*METHODS, "random")]
    write_csv(out / "matched.csv", equal)
    write_csv(out / "matched_per_video.csv", matched_per_video(by_video))
    for s in summary[:4]:
        print(s)


if __name__ == "__main__":
    main()
