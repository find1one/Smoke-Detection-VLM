"""Score saved predictions at archived sample frames and replay them over dense labels.

Replay holds the latest prediction in each video, assuming it is available at
its sample frame. The archived sample keys define every update, including at U
frames. The scorer excludes unknown labels separately for each target.
"""

from collections import Counter
import csv
from itertools import groupby
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
YOLO = EXPERIMENTS / "yolo_baseline"
QWEN_RESULTS = EXPERIMENTS / "prompt_rescore_v5" / "results"
PROMPTS = ("original", "independent", "v2-A", "v2-B", "v2-C", "v3", "v4")
COMPARISON_PROMPTS = ("v2-A", "v3")
QWEN_MODEL = "Qwen3-VL-2B-Instruct"
COMPARISON_STEM = "yolo_vs_v2a_vs_v3"


def write_csv(path, fields, rows, *, encoding="utf-8"):
    with path.open("w", encoding=encoding, newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def read_qwen_predictions(prediction_path, sampled, scoring):
    fields = ("video_id", "frame_id", "pred_smoke", "pred_flame")
    predictions = {}
    for (video, frame_id), pair, status in scoring["read_rows"](prediction_path, (fields,)):
        key = (video, frame_id - 1)
        if key in predictions or status not in (None, "ok") or any(value not in ("0", "1") for value in pair):
            raise ValueError(f"{prediction_path.name}: invalid or repeated prediction at {key}")
        predictions[key] = (*pair, scoring["union"](*pair))
    if predictions.keys() != sampled.keys():
        missing = sampled.keys() - predictions.keys()
        extra = predictions.keys() - sampled.keys()
        raise ValueError(f"{prediction_path.name}: {len(missing)} missing and {len(extra)} extra sample keys; "
                         f"first mismatch {min(missing | extra)}")
    return predictions


def score_qwen(prompt, truth, predictions, scoring):
    metrics = scoring["score"](truth, predictions)
    for target, values in metrics.items():
        fp, tn = values["FP"], values["TN"]
        yield (QWEN_MODEL, prompt, "", target.title(),
               values["precision"], values["recall"], values["f1"], scoring["rate"](fp, fp + tn),
               values["TP"], fp, values["FN"], tn, values["scored"])


def latest_sample_frames(dense, sampled):
    latest = {}
    for video, frames in groupby(sorted(dense), key=lambda frame: frame[0]):
        anchor = (video, 0)
        if anchor not in sampled:
            raise ValueError(f"{video}: missing prediction anchor at frame_idx=0")
        for frame in frames:
            if frame in sampled:
                anchor = frame
            latest[frame] = anchor
    return latest


def eligible_counts(truth, report, target_names):
    counts = {target: sum(values[i] != "U" for values in truth.values())
              for i, target in enumerate(target_names)}
    if any(row[-1] != counts[row[3]] for row in report):
        raise ValueError("Models did not use identical eligible frames")
    return counts


def comparison_rows(scope, mode, frames, source_frames, report):
    return [(scope, *row[:4], frames, source_frames, "已评测", *row[4:], mode, frames) for row in report]


def main():
    scoring = runpy.run_path(str(EXPERIMENTS / "eval_frozen_v5" / "score.py"))
    yolo = runpy.run_path(str(YOLO / "run_dense_eval.py"))
    dense, archived_sampled, _ = yolo["load_labels"](scoring)
    sampled = {key: dense[key] for key in archived_sampled}
    latest = latest_sample_frames(dense, sampled)

    predicted = yolo["read_predictions"](YOLO / "results" / yolo["PREDICTIONS"], dense)
    dense_metrics, sampled_metrics = yolo["score_thresholds"](dense, sampled, predicted, scoring)
    held_confidences = {frame: predicted[anchor] for frame, anchor in latest.items()}
    held_metrics, held_on_samples = yolo["score_thresholds"](dense, sampled, held_confidences, scoring)
    if held_on_samples != sampled_metrics:
        raise ValueError("Broadcast changed YOLO metrics at the sample frames")

    dense_report = [("YOLO", "", *metrics) for metrics in dense_metrics]
    sampled_report = [("YOLO", "", *metrics) for metrics in sampled_metrics]
    held_report = [("YOLO", "", *metrics) for metrics in held_metrics]

    for prompt in PROMPTS:
        directory = EXPERIMENTS / "prompt_v4" / "comparison" if prompt == "v4" else QWEN_RESULTS
        predictions = read_qwen_predictions(directory / f"{prompt}_aligned.csv", sampled, scoring)
        sampled_report.extend(score_qwen(prompt, sampled, predictions, scoring))
        if prompt in COMPARISON_PROMPTS:
            held_predictions = {frame: predictions[anchor] for frame, anchor in latest.items()}
            held_report.extend(score_qwen(prompt, dense, held_predictions, scoring))

    sampled_n = eligible_counts(sampled, sampled_report, yolo["TARGET_NAMES"])
    dense_n = eligible_counts(dense, dense_report + held_report, yolo["TARGET_NAMES"])
    selected_sampled = [row for row in sampled_report if row[0] == "YOLO" or row[1] in COMPARISON_PROMPTS]
    sampled_comparison = comparison_rows("sampled_2547", "sampled", len(sampled), len(sampled), selected_sampled)
    dense_comparison = comparison_rows("dense_all", "dense", len(dense), len(dense), dense_report)
    dense_comparison.extend(comparison_rows("dense_all", "sampled_broadcast", len(dense), len(sampled), held_report))

    metric_fields = ("Model", "Prompt", *yolo["METRIC_FIELDS"])
    comparison_fields = ("Scope", "Model", "Prompt", "Threshold", "Target", "ScopeFrames",
                         "PredictionFramesAvailable", "Status", *metric_fields[4:],
                         "PredictionMode", "PredictionFramesCovered")
    with TemporaryDirectory(dir=HERE, prefix=".rescore-") as temporary:
        output = Path(temporary)
        write_csv(output / "gt_v6_from_dense.csv", scoring["GT_FIELDS"],
                  [(video, index + 1, *values[:2]) for (video, index), values in sampled.items()])
        write_csv(output / "metrics_sampled_2547.csv", metric_fields, sampled_report)
        write_csv(output / "metrics_dense.csv", metric_fields, dense_report)
        # Excel uses the BOM to read the Chinese Status column correctly on double-click.
        for filename, rows in (
            (f"{COMPARISON_STEM}_sampled_2547.csv", sampled_comparison),
            (f"{COMPARISON_STEM}_dense_all.csv", dense_comparison),
            (f"{COMPARISON_STEM}.csv", sampled_comparison + dense_comparison),
        ):
            write_csv(output / filename, comparison_fields, rows, encoding="utf-8-sig")
        for path in output.iterdir():
            path.replace(HERE / path.name)

    changed = Counter(video for (video, idx), values in sampled.items() if values != archived_sampled[video, idx])
    print(f"Scored {len(dense)} dense frames and {len(sampled)} aligned sampled frames.")
    print(f"Changed sampled labels: {sum(changed.values())} frames; by video: {dict(changed)}")
    print(f"Sampled valid counts: {sampled_n}")
    print(f"Dense valid counts: {dense_n}")


if __name__ == "__main__":
    main()
