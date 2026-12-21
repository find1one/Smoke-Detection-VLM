"""Zero-shot Qwen3-VL smoke/fire benchmark; labels are never passed to the model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
PROMPT = ("You are inspecting a fixed-camera surveillance video. Judge ONLY the LAST "
          "frame. Is visible smoke from a fire, or a visible flame, present in that "
          "last frame? Do not infer visibility from earlier frames. Do not confuse "
          "clouds, fog, dust, steam, vehicle exhaust, headlights, or reflections "
          "with fire smoke or flame. Return exactly one JSON object with boolean "
          "keys smoke and fire and a short evidence string, for example "
          '{"smoke":false,"fire":false,"evidence":"clear scene"}.')
SUFFIXES = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".m4v"}
FIELDS = ["video", "frame", "time_s", "gt_smoke", "gt_fire", "gt_union", "pred_smoke", "pred_fire", "pred_union",
          "status", "evidence", "raw", "preprocess_s", "generate_s", "window_s", "peak_gpu_mb"]


def read_labels(path: Path):
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    sheet = wb.worksheets[0]
    rows = list(sheet.values)
    expected = (None, "Smoke?", "SOccurs", "Sends", "Fire?", "FOccurs", "Fends", "WholeFrames")
    if tuple(rows[0][:8]) != expected:
        raise ValueError(f"Unexpected label columns: {rows[0]}")
    labels = {}
    for r in rows[1:]:
        if not r or not r[0]:
            continue
        name = str(r[0]).strip()
        if name.casefold() in (n.casefold() for n in labels):
            raise ValueError(f"Duplicate video label: {name}")
        total = int(r[7])
        intervals = {}
        for key, flag, start, end in (("smoke", r[1], r[2], r[3]), ("fire", r[4], r[5], r[6])):
            if flag not in (0, 1):
                raise ValueError(f"{name}: {key} flag must be 0 or 1")
            if flag == 0:
                if start not in (None, "\\") or end not in (None, "\\"):
                    raise ValueError(f"{name}: inconsistent absent {key} interval")
                intervals[key] = None
            else:
                a, b = int(start), int(end)
                if not (1 <= a <= b <= total):
                    raise ValueError(f"{name}: invalid {key} interval {a}..{b} / {total}")
                intervals[key] = (a, b)
        labels[name] = {"total": total, **intervals}
    if not labels:
        raise ValueError("No label rows")
    return labels


def read_binary_labels(path: Path):
    """Read 1-based union intervals; repeated video rows represent disjoint events."""
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    rows = list(wb.worksheets[0].values)
    header = ("Video", "WholeFrames", "PositiveFrom", "PositiveTo", "Status", "Evidence")
    if not rows or tuple(rows[0][:6]) != header:
        raise ValueError(f"Binary label header must be {header}")
    result = {}
    for row in rows[1:]:
        if not row or not row[0]:
            break  # Notes below the first blank row are not label records.
        name = str(row[0]).strip()
        total, a, b = map(int, row[1:4])
        if not 1 <= a <= b <= total:
            raise ValueError(f"Invalid binary label range for {name}: {a}..{b}/{total}")
        key = next((n for n in result if n.casefold() == name.casefold()), name)
        if key not in result:
            result[key] = {"total": total, "union": [], "status": str(row[4]), "evidence": str(row[5])}
        record = result[key]
        if total != record["total"] or str(row[4]) != record["status"]:
            raise ValueError(f"Conflicting total/status across {name} intervals")
        if record["union"] and a <= record["union"][-1][1]:
            raise ValueError(f"Overlapping or unordered union intervals for {name}")
        record["union"].append((a, b))
    if not result:
        raise ValueError("No binary labels found")
    return result


def discover_videos(folder: Path, labels, selection=None, require_all=False):
    if not folder.is_dir():
        raise FileNotFoundError(f"Video folder is inaccessible: {folder}")
    files = defaultdict(list)
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUFFIXES:
            files[p.stem.casefold()].append(p)
    if require_all and selection:
        raise ValueError("--require-all-videos cannot be used with --video")
    if require_all:
        unlabelled = sorted(str(p) for stem, paths in files.items()
                            if stem not in {n.casefold() for n in labels} for p in paths)
        if unlabelled:
            raise ValueError("Video files without matching labels (full-set run stopped): " + str(unlabelled))
    selected = [selection] if selection else list(labels)
    unknown = [s for s in selected if s not in labels]
    if unknown:
        raise ValueError(f"Unknown label name(s): {unknown}")
    matches = {}
    missing = []
    for name in selected:
        candidates = files[name.casefold()]
        if len(candidates) > 1:
            raise ValueError(f"Ambiguous files for {name}: {candidates}")
        if not candidates:
            missing.append(name)
        else:
            matches[name] = candidates[0]
    if missing:
        raise FileNotFoundError(f"Missing video(s) with these exact filename stems: {missing}")
    return matches


def ground_truth(label, frame):
    return {k: int(v is not None and v[0] <= frame <= v[1]) for k, v in
            ((k, label[k]) for k in ("smoke", "fire"))}


def prepare_video(name, path, label, frame_dir, interval_s, jpeg_quality, inference_only=False):
    import cv2
    t0 = time.perf_counter()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        raise RuntimeError(f"Invalid FPS for {path}: {fps}")
    stride = max(1, round(fps * interval_s))
    out_dir = frame_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    anchors = []
    count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        count += 1  # Spreadsheet frame numbers are 1-based.
        if (count - 1) % stride:
            continue
        dest = out_dir / f"{count:08d}.jpg"
        if not cv2.imwrite(str(dest), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
            raise RuntimeError(f"JPEG write failed: {dest}")
        gt = ({"smoke": "", "fire": ""} if inference_only or "union" in label
              else ground_truth(label, count))
        gt_union = ("" if inference_only else int(any(a <= count <= b for a, b in label["union"]))
                    if "union" in label else int(bool(gt["smoke"] or gt["fire"])))
        anchors.append({"video": name, "frame": count, "time_s": round((count - 1) / fps, 6),
                        "gt_smoke": gt["smoke"], "gt_fire": gt["fire"],
                        "gt_union": gt_union, "image": str(dest)})
    capture.release()
    if count != label["total"] and not inference_only:
        raise ValueError(f"{name}: decoded {count} frames, spreadsheet says {label['total']}. "
                         "Check that the file and label correspond before evaluating.")
    return anchors, {"video": name, "path": str(path), "fps": fps, "frame_count": count,
                     "spreadsheet_whole_frames": label["total"], "stride_frames": stride,
                     "decode_save_s": round(time.perf_counter() - t0, 4)}


def parse_answer(raw):
    # Require an unambiguous JSON response; never turn a parsing failure into 'no fire'.
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    try:
        obj = json.loads(cleaned)
        if type(obj) is not dict or type(obj.get("smoke")) is not bool or type(obj.get("fire")) is not bool:
            raise ValueError("Expected JSON booleans smoke and fire")
        return int(obj["smoke"]), int(obj["fire"]), str(obj.get("evidence", ""))[:250]
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid model answer: {exc}: {raw[:400]}") from exc


def load_model(model_id):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        print("WARNING: CUDA unavailable; CPU inference may take a very long time.", file=sys.stderr)
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype="auto", device_map="auto")
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return model, processor, round(time.perf_counter() - start, 4)


def build_video_messages(image_paths, fps):
    """Pass decoded PIL frames directly; file:// URLs are unreliable on Windows."""
    from PIL import Image
    frames = []
    for path in image_paths:
        with Image.open(path) as frame:
            frames.append(frame.convert("RGB"))
    return [{"role": "user", "content": [
        {"type": "video", "video": frames, "sample_fps": fps, "max_pixels": 448 * 448},
        {"type": "text", "text": PROMPT}]}]


def infer(model, processor, image_paths, fps):
    import torch
    from qwen_vl_utils import process_vision_info
    t0 = time.perf_counter()
    messages = build_video_messages(image_paths, fps)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos, kwargs = process_vision_info(messages, image_patch_size=16,
                                                  return_video_kwargs=True, return_video_metadata=True)
    videos, metadata = zip(*videos)
    inputs = processor(text=text, images=images, videos=list(videos),
                       video_metadata=list(metadata), return_tensors="pt", do_resize=False,
                       **kwargs).to(model.device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    preprocess_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    generate_s = time.perf_counter() - t1
    answer = processor.batch_decode([o[len(i):] for i, o in zip(inputs.input_ids, output)],
                                    skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    peak = round(torch.cuda.max_memory_allocated() / 1048576, 1) if torch.cuda.is_available() else None
    return answer, round(preprocess_s, 4), round(generate_s, 4), peak


def evaluate(rows, labels, video_info, config):
    binary = bool(config.get("binary_label_mode"))
    report = {"model": config["model"], "training_seconds_this_experiment": 0,
              "method": "zero-shot; no parameter updates; sampled anchor frames only",
              "load_seconds": config.get("load_seconds"), "videos": len(video_info),
              "videos_with_predictions": len({r["video"] for r in rows}),
              "sampled_anchors": len(rows), "failed_or_invalid": sum(r["status"] != "ok" for r in rows)}
    if binary:
        report["label_scope"] = "PROVISIONAL smoke-or-fire union only; no smoke/fire subclass metrics"
        report["label_status"] = {name: labels[name]["status"] for name in video_info}
    valid = [r for r in rows if r["status"] == "ok"]
    report["valid_anchors"] = len(valid)
    report["coverage"] = len(valid) / len(rows) if rows else None
    report["metrics"] = {}
    for kind in (("union",) if binary else ("smoke", "fire", "union")):
        def value(row, prefix):
            return int(row[f"{prefix}_{kind}"])
        tp = sum(value(r, "gt") and value(r, "pred") for r in valid)
        tn = sum(not value(r, "gt") and not value(r, "pred") for r in valid)
        fp = sum(not value(r, "gt") and value(r, "pred") for r in valid)
        fn = sum(value(r, "gt") and not value(r, "pred") for r in valid)
        div = lambda n, d: n / d if d else None
        neg_hours = sum(video_info[r["video"]]["stride_frames"] / video_info[r["video"]]["fps"]
                        for r in valid if not value(r, "gt")) / 3600
        report["metrics"][kind] = {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
            "specificity": div(tn, tn + fp), "f1": div(2 * tp, 2 * tp + fp + fn),
            "false_positive_windows_per_negative_hour_approx": div(fp, neg_hours),
            "negative_exposure_hours_approx": neg_hours}
    timings = [float(r["window_s"]) for r in valid]
    report["time"] = {"decode_save_s": sum(i["decode_save_s"] for i in video_info.values()),
                      "total_window_s": sum(float(r["window_s"]) for r in rows),
                      "preprocess_s": sum(float(r["preprocess_s"]) for r in rows),
                      "generate_s": sum(float(r["generate_s"]) for r in rows),
                      "mean_window_s": statistics.mean(timings) if timings else None,
                      "p95_window_s": sorted(timings)[math.ceil(.95 * len(timings)) - 1] if timings else None,
                      "peak_gpu_mb": max((float(r["peak_gpu_mb"]) for r in rows if r["peak_gpu_mb"] != ""), default=None)}
    report["event_delays_s"] = {}
    if not valid:
        report["metrics"] = None
        report["event_delays_s"] = None
        report["error"] = "No valid model predictions; inspect predictions.csv before reporting scores."
        return report
    for kind in (("union",) if binary else ("smoke", "fire")):
        events = []
        for name, meta in video_info.items():
            intervals = labels[name][kind] if binary else ([labels[name][kind]] if labels[name][kind] else [])
            for a, b in intervals:
                candidates = [r for r in valid if r["video"] == name and a <= int(r["frame"]) <= b
                              and int(r[f"pred_{kind}"]) == 1]
                events.append({"video": name, "onset_frame": a, "end_frame": b,
                               "detected": bool(candidates),
                               "delay_s": round((int(candidates[0]["frame"]) - a) / meta["fps"], 4)
                               if candidates else None})
        report["event_delays_s"][kind] = events
    return report


def inference_only_report(rows, video_info, config):
    timings = [float(r["window_s"]) for r in rows]
    return {"model": config["model"], "training_seconds_this_experiment": 0,
            "mode": "inference_only", "label_alignment": "unverified",
            "metrics": None, "note": "No ground truth was used; accuracy/precision/recall are unavailable.",
            "load_seconds": config.get("load_seconds"), "sampled_anchors": len(rows),
            "valid_responses": sum(r["status"] == "ok" for r in rows),
            "failed_or_invalid": sum(r["status"] != "ok" for r in rows),
            "time": {"decode_save_s": sum(x["decode_save_s"] for x in video_info.values()),
                     "total_window_s": sum(timings),
                     "preprocess_s": sum(float(r["preprocess_s"]) for r in rows),
                     "generate_s": sum(float(r["generate_s"]) for r in rows),
                     "mean_window_s": statistics.mean(timings) if timings else None,
                     "p95_window_s": sorted(timings)[math.ceil(.95 * len(timings)) - 1] if timings else None,
                     "peak_gpu_mb": max((float(r["peak_gpu_mb"]) for r in rows
                                         if r["peak_gpu_mb"] != ""), default=None)}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--videos", type=Path, default=Path(r"D:\FirstSelectedvideos"))
    p.add_argument("--labels", type=Path, default=Path(__file__).with_name("FrameTag.xlsx"))
    p.add_argument("--binary-labels", type=Path, help="Provisional binary smoke-or-fire label workbook; only union metrics")
    p.add_argument("--out", type=Path, default=Path("qwen_fire_results"))
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--video", help="Pilot a single labeled video by name, e.g. Fire1")
    p.add_argument("--require-all-videos", action="store_true",
                   help="Stop if any supported video in --videos lacks a matching label")
    p.add_argument("--interval-s", type=float, default=1.0)
    p.add_argument("--clip-frames", type=int, default=4)
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--max-anchors", type=int, default=0, help="Only for a pilot; 0 means all")
    p.add_argument("--prepare-only", action="store_true", help="Validate labels/videos and export sampled frames without model")
    p.add_argument("--inference-only", action="store_true", help="Run model without any ground-truth metrics when labels do not align")
    a = p.parse_args()
    if a.interval_s <= 0 or a.clip_frames < 2 or not 1 <= a.jpeg_quality <= 100 or a.max_anchors < 0:
        p.error("Invalid sampling/clip/JPEG arguments")
    if a.binary_labels and a.inference_only:
        p.error("Choose --binary-labels or --inference-only, not both")
    labels = read_binary_labels(a.binary_labels) if a.binary_labels else read_labels(a.labels)
    matched = discover_videos(a.videos, labels, a.video, require_all=a.require_all_videos)
    a.out.mkdir(parents=True, exist_ok=True)
    anchors, info = [], {}
    for name, path in matched.items():
        sub, meta = prepare_video(name, path, labels[name], a.out / "sampled_frames",
                                  a.interval_s, a.jpeg_quality, inference_only=a.inference_only)
        anchors.extend(sub)
        info[name] = meta
        print(f"Prepared {name}: {meta['frame_count']} frames, {len(sub)} anchors, {meta['fps']:.4f} fps", flush=True)
    if a.max_anchors:
        anchors = anchors[:a.max_anchors]
    active_label_path = a.binary_labels or a.labels
    config = {"model": a.model, "prompt": PROMPT, "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
              "label_sha256": hashlib.sha256(active_label_path.read_bytes()).hexdigest(),
              "label_file": str(active_label_path), "binary_label_mode": bool(a.binary_labels), "interval_s": a.interval_s,
              "clip_frames": a.clip_frames, "jpeg_quality": a.jpeg_quality, "max_anchors": a.max_anchors,
              "selected_videos": list(info), "video_metadata": info, "python": platform.python_version(),
              "require_all_videos": a.require_all_videos,
              "inference_only": a.inference_only,
              "label_basis": "1-based inclusive intervals; 1-based decoded frame index",
              "note": "Constant-FPS assumption; pilot or partial runs cannot be reported as full-set metrics."}
    if a.prepare_only:
        (a.out / "manifest.json").write_text(json.dumps({"config": config, "anchors": anchors}, indent=2), encoding="utf-8")
        print(f"Validated {len(anchors)} anchors. No VLM inference was run.")
        return
    model, processor, load_s = load_model(a.model)
    config["load_seconds"] = load_s
    config["load_seconds_includes_any_first_run_download"] = True
    config["torch"] = __import__("torch").__version__
    config["transformers"] = __import__("transformers").__version__
    config["model_commit"] = getattr(model.config, "_commit_hash", None)
    (a.out / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    results = []
    history = defaultdict(list)
    with (a.out / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for anchor in anchors:
            previous = history[anchor["video"]]
            previous.append(anchor["image"])
            window = previous[-a.clip_frames:]
            window = [window[0]] * (a.clip_frames - len(window)) + window
            row = {k: anchor[k] for k in ("video", "frame", "time_s", "gt_smoke", "gt_fire", "gt_union")}
            row.update({"pred_smoke": "", "pred_fire": "", "pred_union": "", "status": "", "evidence": "", "raw": "",
                        "preprocess_s": 0, "generate_s": 0, "window_s": 0, "peak_gpu_mb": ""})
            t0 = time.perf_counter()
            try:
                raw, pre, gen, peak = infer(model, processor, window, info[anchor["video"]]["fps"] / info[anchor["video"]]["stride_frames"])
                row.update(raw=raw, preprocess_s=pre, generate_s=gen, peak_gpu_mb=peak or "")
                smoke, fire, evidence = parse_answer(raw)
                row.update(pred_smoke=smoke, pred_fire=fire, pred_union=int(bool(smoke or fire)),
                           evidence=evidence, status="ok")
            except ValueError as exc:
                row["status"] = "invalid_response"
                row["evidence"] = str(exc)[:250]
            except Exception as exc:
                row["status"] = "inference_error"
                row["evidence"] = repr(exc)[:250]
                print(f"ERROR {anchor['video']} frame {anchor['frame']}: {exc}", file=sys.stderr)
            row["window_s"] = round(time.perf_counter() - t0, 4)
            writer.writerow(row)
            f.flush()
            results.append(row)
            if len(results) % 20 == 0:
                print(f"Completed {len(results)}/{len(anchors)} windows", flush=True)
    report = (inference_only_report(results, info, config) if a.inference_only
              else evaluate(results, labels, info, config))
    (a.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
