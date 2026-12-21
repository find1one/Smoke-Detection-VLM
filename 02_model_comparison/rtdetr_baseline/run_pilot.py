"""Evaluate the FireViewer LiteRT infer signature on evenly spaced frozen points."""
import argparse
import csv
import hashlib
import json
import runpy
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
WEIGHTS = HERE / "weights" / "model.tflite"
EXPECTED_SHA = "cd2c38cf21c139cf1f9fac45b4ccd6570b8cc3d8d4e5af21561e81c4e13ca565"
GT = EXPERIMENTS / "eval_from_dense_v6" / "gt_v6_from_dense.csv"


def sample_points(scoring):
    truth = {}
    groups = defaultdict(list)
    for key, pair, _ in scoring["read_rows"](GT, (scoring["GT_FIELDS"],)):
        if key in truth or not set(pair) <= {"0", "1", "U"}:
            raise ValueError(f"Invalid frozen row {key}")
        truth[key] = (*pair, scoring["union"](*pair))
        groups[key[0]].append(key[1])
    if len(groups) != 11 or len(truth) != 2547:
        raise ValueError("Unexpected frozen evaluation set")
    selected = {}
    for video, ids in groups.items():
        ids.sort()
        points = np.linspace(0, len(ids) - 1, min(12, len(ids))).round().astype(int)
        selected[video] = [ids[i] for i in points]
    return selected, {(v, i): truth[v, i] for v, ids in selected.items() for i in ids}, truth


def infer_frame(runner, bgr):
    resized = cv2.resize(bgr, (768, 768), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    out = runner(x=tensor)
    detections = out["detections"]
    if detections.shape != (1, 6, 300) or not np.isfinite(detections).all():
        raise ValueError("Unexpected detector output")
    scores = detections[0, 4:].T
    logits = out["logits"][0]
    np.testing.assert_allclose(scores, 1 / (1 + np.exp(-logits)), atol=1e-5, rtol=1e-5)
    if scores.min() < 0 or scores.max() > 1:
        raise ValueError("Invalid class score")
    return tuple(map(float, scores.max(axis=0)))


def run_video(runner, video, path, ids):
    needed = set(ids)
    result = {}
    capture = cv2.VideoCapture(str(path))
    try:
        for i in range(1, max(ids)+1):
            if not capture.grab():
                raise ValueError(f"Cannot decode {video} at frame {i}")
            if i in needed:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot retrieve {video} frame {i}")
                result[video, i] = infer_frame(runner, frame)
    finally:
        capture.release()
    return result


def score_detector(scores, truth, threshold, scoring):
    pred = {}
    for key, pair in scores.items():
        smoke, flame = (str(int(p >= threshold)) for p in pair)
        pred[key] = (smoke, flame, scoring["union"](smoke, flame))
    return scoring["score"](truth, pred)


def write_threshold_diagnostics(path, scores, truth, scoring):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("threshold", "source", "target", "TP", "FP", "FN", "TN", "N", "F1"))
        for threshold, source in ((0.02, "upstream independent benchmark"), (0.10, "Android config")):
            for target, m in score_detector(scores, truth, threshold, scoring).items():
                writer.writerow((threshold, source, target, m["TP"], m["FP"], m["FN"], m["TN"],
                                 m["scored"], m["f1"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_dir", type=Path)
    args = parser.parse_args()
    with WEIGHTS.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != EXPECTED_SHA:
            raise ValueError("Checkpoint SHA-256 mismatch")
    scoring = runpy.run_path(str(EXPERIMENTS / "eval_frozen_v5" / "score.py"))
    comparison = runpy.run_path(str(EXPERIMENTS / "eval_from_dense_v6" / "rescore_from_dense.py"))
    yolo = runpy.run_path(str(EXPERIMENTS / "yolo_baseline" / "run_dense_eval.py"))
    locate = runpy.run_path(str(EXPERIMENTS / "dense_labeling" / "prepare_dense_labels.py"))["locate_videos"]
    selected, truth, full_truth = sample_points(scoring)
    videos = locate(args.video_dir, selected)
    start = time.perf_counter()
    interpreter = Interpreter(model_content=WEIGHTS.read_bytes(), num_threads=8,
                              experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    runner = interpreter.get_signature_runner("infer")
    conf = {}
    for video, ids in selected.items():
        conf.update(run_video(runner, video, videos[video], ids))
        print(f"{video}: {len(ids)} points, total {len(conf)} in {time.perf_counter()-start:.1f}s", flush=True)
    run_seconds = time.perf_counter()-start
    if conf.keys() != truth.keys():
        raise ValueError("Pilot prediction keys differ from the frozen frame selection")

    dense_predictions = EXPERIMENTS / "yolo_baseline" / "results" / yolo["PREDICTIONS"]
    yc = {(v, i+1): tuple(map(float, pair)) for (v, i), pair in
          yolo["read_frame_rows"](dense_predictions, yolo["PREDICTION_FIELDS"][2:]) if (v, i+1) in truth}
    if yc.keys() != truth.keys():
        raise ValueError("YOLO predictions missing")

    reports = []
    for name, scores in (("RT-DETRv2-R50 LiteRT", conf), ("YOLOv8n", yc)):
        for threshold in (0.25, 0.50):
            reports.append((name, threshold, score_detector(scores, truth, threshold, scoring)))
    # The shared Qwen loader expects zero-based keys.
    for prompt in ("v2-A", "v3"):
        pred = comparison["read_qwen_predictions"](
            EXPERIMENTS / "prompt_rescore_v5" / "results" / f"{prompt}_aligned.csv",
            {(v, i-1): values for (v, i), values in full_truth.items()}, scoring)
        reports.append((f"Qwen3-VL-2B {prompt}", "", scoring["score"](
            truth, {(v, i): pred[v, i-1] for v, i in truth})))
    results = HERE / "pilot_results"
    results.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=results) as tmp:
        out = Path(tmp)
        write_threshold_diagnostics(out / "threshold_diagnostics.csv", conf, truth, scoring)
        with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("video_id", "frame_id", "smoke_gt", "flame_gt", "smoke_raw_max",
                             "flame_raw_max", "smoke_max_conf", "fire_max_conf"))
            for key, pair in conf.items():
                writer.writerow((*key, *truth[key][:2], *pair, *(p if p >= 0.05 else 0 for p in pair)))
        with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("Model", "threshold", "target", "Precision", "Recall", "F1", "FPR",
                             "TP", "FP", "FN", "TN", "N"))
            for name, threshold, metrics in reports:
                for target, m in metrics.items():
                    writer.writerow((name, threshold, target, m["precision"], m["recall"], m["f1"],
                                     scoring["rate"](m["FP"], m["FP"] + m["TN"]),
                                     m["TP"], m["FP"], m["FN"], m["TN"], m["scored"]))
        (out / "run_info.json").write_text(json.dumps(dict(
            revision="de16c329e7e587633350bae44f33d229316d9e42", weight_sha256=EXPECTED_SHA,
            gt_sha256=hashlib.sha256(GT.read_bytes()).hexdigest(), frames=len(conf),
            frames_per_video={v:len(idx) for v, idx in selected.items()}, device="CPU", threads=8,
            run_seconds=run_seconds, preprocessing="RGB, bilinear stretch 768x768, NCHW float32 [0,1]"),
            indent=2), encoding="utf-8")
        for file in out.iterdir():
            file.replace(results / file.name)


if __name__ == "__main__":
    main()
