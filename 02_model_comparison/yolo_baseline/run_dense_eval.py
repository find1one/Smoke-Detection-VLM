"""Run YOLO on every decoded frame and score dense and frozen sampled labels."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import chain
import json
import math
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


BASELINE = Path(__file__).resolve().parent
DENSE_DIR = BASELINE.parent / "dense_labeling"
FROZEN_DIR = BASELINE.parent / "eval_frozen_v5"
RESULTS = BASELINE / "results"
PREDICTIONS = "yolo_dense_predictions.csv"
PREDICTION_FIELDS = ("video_id", "frame_idx", "smoke_max_conf", "fire_max_conf")
METRIC_FIELDS = ("threshold", "target", "Precision", "Recall", "F1", "FPR", "TP", "FP", "FN", "TN", "N")
TARGET_NAMES = ("Smoke", "Flame", "Union")
INFERENCE_CONF = 0.05
THRESHOLDS = (0.25, 0.50)
IMAGE_SIZE = 640


def read_frame_rows(path, value_fields):
    fields = ("video_id", "frame_idx", *value_fields)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name}: expected columns {fields}")
        for row in reader:
            video_id, index = row["video_id"], row["frame_idx"]
            if not video_id or not index or not index.isascii() or not index.isdecimal():
                raise ValueError(f"{path.name}:{reader.line_num}: invalid video ID or zero-based frame index")
            key = (video_id, int(index))
            if key in seen:
                raise ValueError(f"{path.name}:{reader.line_num}: repeated frame {key}")
            seen.add(key)
            yield key, tuple(row[field] for field in value_fields)


def load_labels(scorer):
    dense = {}
    for key, pair in read_frame_rows(DENSE_DIR / "gt_dense_draft.csv", ("smoke", "fire")):
        if any(label not in ("0", "1", "U") for label in pair):
            raise ValueError(f"Dense labels at {key} must be 0, 1, or U: {pair}")
        dense[key] = (*pair, scorer["union"](*pair))
    sampled = {
        (video, frame_id - 1): labels
        for (video, frame_id), labels in scorer["load_ground_truth"]().items()
    }
    counts = Counter(video for video, _ in dense)
    if len(sampled) != 2547 or len(counts) != 11 or set(counts) != {video for video, _ in sampled}:
        raise ValueError("Expected the same 11 videos in both tables and 2,547 frozen sampled frames")
    outside = sampled.keys() - dense.keys()
    if outside:
        raise ValueError(f"Frozen frame absent from dense labels after frame_id - 1: {min(outside)}")
    expected = {(video, index) for video, count in counts.items() for index in range(count)}
    if missing := expected - dense.keys():
        raise ValueError(f"Dense labels have a gap or incorrect starting index. First missing frame: {min(missing)}")
    return dense, sampled, counts


def preflight(video_dir, counts):
    # Reuse the decoder and file matching rules that produced the dense labels.
    prepare = runpy.run_path(str(DENSE_DIR / "prepare_dense_labels.py"))
    videos = prepare["locate_videos"](video_dir, counts)
    checked = {}
    for video in counts:
        decoded, video_fps, declared = prepare["inspect_video"](videos[video])
        print(f"{video}: labels={counts[video]} decoded={decoded} container={declared:g}", flush=True)
        if decoded != counts[video]:
            raise ValueError(f"{video}: label/decoded frame count mismatch ({counts[video]} vs {decoded})")
        checked[video] = {
            "filename": videos[video].name,
            "decoded_frames": decoded,
            "container_frames": declared,
            "video_fps": video_fps,
        }
    return videos, checked


def predict_video(model, predictor, path, video_id, count, class_ids, device, batch_size, writer):
    import cv2

    start = perf_counter()
    frame_idx = 0
    forward_seconds = 0.0
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video {path}")
        while True:
            frames = []
            for _ in range(batch_size):
                ok, image = capture.read()
                if not ok:
                    break
                frames.append(image)
            if not frames:
                break
            if frame_idx + len(frames) > count:
                raise ValueError(f"{video_id}: more decoded frames than dense labels ({count})")
            results = model.predict(
                frames, device=device, imgsz=IMAGE_SIZE, conf=INFERENCE_CONF,
                predictor=predictor, half=False, save=False, verbose=False,
            )
            if len(results) != len(frames):
                raise ValueError(f"{video_id}: model did not return one result per frame at {frame_idx}")
            for result in results:
                if result.boxes is None:
                    raise ValueError(f"{video_id}: missing detection result at frame {frame_idx}")
                maxima = dict.fromkeys(class_ids, 0.0)
                boxes = result.boxes
                for class_id, confidence in zip(boxes.cls.tolist(), boxes.conf.tolist(), strict=True):
                    maxima[class_id] = max(maxima[class_id], confidence)
                writer.writerow((video_id, frame_idx, *(maxima[class_id] for class_id in class_ids)))
                forward_seconds += result.speed["inference"] / 1000
                frame_idx += 1
    finally:
        capture.release()
    if frame_idx != count:
        raise ValueError(f"{video_id}: predicted {frame_idx} frames but dense labels cover {count}")
    return {"pipeline_seconds": perf_counter() - start, "model_forward_seconds": forward_seconds}


def run_inference(videos, counts, checked, requested_device, batch_size):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionPredictor

    class CpuPostprocessing(DetectionPredictor):
        """Keep the stock detection postprocessing on CPU for this Windows GPU run."""

        def postprocess(self, preds, img, orig_imgs, **kwargs):
            if isinstance(preds, (list, tuple)):
                preds = preds[0]
            return super().postprocess(preds.cpu(), img, orig_imgs, **kwargs)

    candidates = sorted(path for path in (BASELINE / "weights").glob("*.pt") if path.is_file())
    if len(candidates) != 1:
        raise ValueError(f"Expected one .pt file in weights/, found {len(candidates)}")
    weights = candidates[0]
    device = ("0" if torch.cuda.is_available() else "cpu") if requested_device == "auto" else requested_device
    if device == "0" and not torch.cuda.is_available():
        raise ValueError("The requested CUDA device is unavailable in this Python environment")
    device_name = torch.cuda.get_device_name(0) if device == "0" else "CPU"

    load_start = perf_counter()
    model = YOLO(str(weights))
    names = model.names
    print(f"model.names = {names}", flush=True)
    if model.task != "detect" or len(names) != 2 or set(names.values()) != {"smoke", "fire"}:
        raise ValueError("Expected a detection model with smoke and fire as its two classes")
    class_ids = tuple(next(key for key, name in names.items() if name == target) for target in ("smoke", "fire"))
    load_seconds = perf_counter() - load_start
    print(f"Device: {device_name}; CPU postprocessing; batch size={batch_size}; "
          f"capture conf={INFERENCE_CONF}", flush=True)

    pipeline_start = perf_counter()
    with TemporaryDirectory(dir=RESULTS, prefix=".predictions-") as temporary:
        staged = Path(temporary) / PREDICTIONS
        with staged.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(PREDICTION_FIELDS)
            for video_id, path in videos.items():
                stats = predict_video(model, CpuPostprocessing, path, video_id, counts[video_id], class_ids,
                                      device, batch_size, writer)
                checked[video_id].update(stats)
                print(f"{video_id}: inferred {counts[video_id]} frames in {stats['pipeline_seconds']:.2f}s", flush=True)
        staged.replace(RESULTS / PREDICTIONS)
    pipeline_seconds = perf_counter() - pipeline_start
    frames = sum(counts.values())
    forward_seconds = sum(video["model_forward_seconds"] for video in checked.values())
    return {
        "weights": f"weights/{weights.name}",
        "weights_sha256": sha256(weights.read_bytes()).hexdigest(),
        "model_names": names,
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "device": device,
        "device_name": device_name,
        "postprocess_device": "cpu",
        "float_precision": "fp32",
        "image_size": IMAGE_SIZE,
        "batch_size": batch_size,
        "inference_confidence_floor": INFERENCE_CONF,
        "frame_count": frames,
        "model_load_seconds": load_seconds,
        "pipeline_seconds": pipeline_seconds,
        "pipeline_fps": frames / pipeline_seconds,
        "pipeline_scope": "Video decoding, preprocessing, model inference, postprocessing, CSV writing, and first-batch startup",
        "model_forward_seconds": forward_seconds,
        "model_forward_fps": frames / forward_seconds if forward_seconds else None,
        "model_forward_scope": "Sum of Ultralytics inference-stage timings across all frames",
        "videos": checked,
    }


def read_predictions(path, dense):
    confidences = {}
    for key, values in read_frame_rows(path, PREDICTION_FIELDS[2:]):
        pair = tuple(float(value) for value in values)
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in pair):
            raise ValueError(f"{path.name}: invalid confidence at {key}: {pair}")
        confidences[key] = pair
    missing = dense.keys() - confidences.keys()
    extra = confidences.keys() - dense.keys()
    if missing or extra:
        raise ValueError(f"{path.name}: mismatch, {len(missing)} missing and {len(extra)} extra, "
                         f"first mismatch {min(chain(missing, extra))}")
    return confidences


def score_thresholds(dense, sampled, confidences, scorer):
    dense_metrics, sampled_metrics = [], []
    for threshold in THRESHOLDS:
        predictions = {
            key: (str(int(smoke >= threshold)), str(int(fire >= threshold)), str(int(max(smoke, fire) >= threshold)))
            for key, (smoke, fire) in confidences.items()
        }
        for labels, rows in ((dense, dense_metrics), (sampled, sampled_metrics)):
            scores = scorer["score"](labels, predictions)
            for name, target in zip(TARGET_NAMES, scorer["TARGETS"], strict=True):
                m = scores[target]
                fpr = scorer["rate"](m["FP"], m["FP"] + m["TN"])
                rows.append((f"{threshold:.2f}", name, m["precision"], m["recall"], m["f1"], fpr,
                             m["TP"], m["FP"], m["FN"], m["TN"], m["scored"]))
    return dense_metrics, sampled_metrics


def save_metrics(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(METRIC_FIELDS)
        writer.writerows(rows)


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, help="Directory containing the original videos")
    parser.add_argument("--device", choices=("auto", "0", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--score-only", action="store_true", help="Reuse saved confidences without invoking YOLO")
    args = parser.parse_args()
    if args.batch_size < 1 or (not args.score_only and args.video_dir is None):
        parser.error("Full inference needs --video-dir and a positive --batch-size")

    # run_path executes the scoring definitions without writing bytecode to the frozen directory.
    scorer = runpy.run_path(str(FROZEN_DIR / "score.py"))
    dense, sampled, counts = load_labels(scorer)
    RESULTS.mkdir(exist_ok=True)
    stats = None
    if not args.score_only:
        check_start = perf_counter()
        videos, checked = preflight(args.video_dir, counts)
        preflight_seconds = perf_counter() - check_start
        stats = run_inference(videos, counts, checked, args.device, args.batch_size)
        stats["preflight_seconds"] = preflight_seconds

    confidence_path = RESULTS / PREDICTIONS
    confidences = read_predictions(confidence_path, dense)
    dense_metrics, sampled_metrics = score_thresholds(dense, sampled, confidences, scorer)
    with TemporaryDirectory(dir=RESULTS, prefix=".metrics-") as temporary:
        staging = Path(temporary)
        save_metrics(staging / "metrics_dense.csv", dense_metrics)
        save_metrics(staging / "metrics_sampled_2547.csv", sampled_metrics)
        if stats is not None:
            stats["total_elapsed_seconds"] = perf_counter() - start
            stats["scoring_thresholds"] = THRESHOLDS
            stats["sampled_frames"] = len(sampled)
            stats["sampled_frames_with_different_dense_labels"] = sum(dense[key] != sampled[key] for key in sampled)
            (staging / "inference_timing.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
            print(f"Total: {stats['frame_count']} frames, {stats['pipeline_fps']:.2f} pipeline FPS, "
                  f"{stats['total_elapsed_seconds']:.2f}s including checks and scoring", flush=True)
        for path in staging.iterdir():
            path.replace(RESULTS / path.name)
    print(f"Scored {len(dense)} dense frames and {len(sampled)} frozen sampled frames at {THRESHOLDS}", flush=True)


if __name__ == "__main__":
    main()
