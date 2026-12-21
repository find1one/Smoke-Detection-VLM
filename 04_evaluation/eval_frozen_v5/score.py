"""Score smoke, flame, and union on the frames in the bundled frozen table."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path


GROUND_TRUTH = Path(__file__).with_name("gt_v5.csv")
GROUND_TRUTH_SHA256 = "530d239f922d839fd8fbea5e708ac9503e4f9436afdfacf389ecad7a6ac06d60"
GT_FIELDS = ("video_id", "frame_id", "smoke_gt", "flame_gt")
PREDICTION_FIELDS = ("video_id", "frame_id", "smoke_pred", "flame_pred")
QWEN_FIELDS = ("video", "frame", "pred_smoke", "pred_fire")
TARGETS = ("smoke", "flame", "union")


def read_rows(path, schemas):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        schema = next((candidate for candidate in schemas if fields.issuperset(candidate)), None)
        if schema is None:
            raise ValueError(f"{path.name}: expected columns {schemas}")
        video_id, frame_id, smoke, flame = schema
        for number, row in enumerate(reader, 2):
            video = row[video_id]
            frame = row[frame_id]
            if not video or not frame or not frame.isascii() or not frame.isdecimal() or int(frame) < 1:
                raise ValueError(f"{path.name}:{number}: expected a video and a positive frame ID")
            yield (video, int(frame)), (row[smoke], row[flame]), row.get("status")


def union(smoke, flame):
    if "1" in (smoke, flame):
        return "1"
    if smoke == flame == "0":
        return "0"
    return "U"


def load_ground_truth():
    if sha256(GROUND_TRUTH.read_bytes()).hexdigest() != GROUND_TRUTH_SHA256:
        raise ValueError(f"{GROUND_TRUTH.name}: frozen table checksum mismatch")
    labels = {}
    for key, values, _ in read_rows(GROUND_TRUTH, (GT_FIELDS,)):
        if key in labels or not all(value in ("0", "1", "U") for value in values):
            raise ValueError(f"{GROUND_TRUTH.name}: invalid or repeated label at {key}")
        labels[key] = (*values, union(*values))
    return labels


def load_predictions(path, labels):
    predictions = {}
    ignored_count = 0
    for key, values, status in read_rows(path, (PREDICTION_FIELDS, QWEN_FIELDS)):
        if key not in labels:
            ignored_count += 1
            continue
        if key in predictions:
            raise ValueError(f"{path.name}: repeated prediction at {key}")
        if status not in (None, "ok") or not all(value in ("0", "1") for value in values):
            raise ValueError(f"{path.name}: invalid prediction at {key}")
        predictions[key] = (*values, union(*values))
    missing = labels.keys() - predictions.keys()
    if missing:
        raise ValueError(f"{path.name}: missing {len(missing)} frozen frames, first missing {min(missing)}")
    return predictions, ignored_count


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def score(labels, predictions):
    counts = {target: Counter() for target in TARGETS}
    for key, truth in labels.items():
        for target, actual, predicted in zip(TARGETS, truth, predictions[key]):
            if actual != "U":
                counts[target][actual, predicted] += 1
    result = {}
    for target, pairs in counts.items():
        tp = pairs["1", "1"]
        tn = pairs["0", "0"]
        fp = pairs["0", "1"]
        fn = pairs["1", "0"]
        scored = tp + tn + fp + fn
        result[target] = {
            "scored": scored, "skipped_u": len(labels) - scored,
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "accuracy": rate(tp + tn, scored),
            "precision": rate(tp, tp + fp),
            "recall": rate(tp, tp + fn),
            "f1": rate(2 * tp, 2 * tp + fp + fn),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="CSV with frozen video and frame IDs and binary predictions")
    args = parser.parse_args()
    try:
        labels = load_ground_truth()
        predictions, ignored_count = load_predictions(args.predictions, labels)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps({
        "ground_truth": GROUND_TRUTH.name,
        "ground_truth_sha256": GROUND_TRUTH_SHA256,
        "frozen_frames": len(labels),
        "ignored_prediction_rows_outside_frozen_table": ignored_count,
        "metrics": score(labels, predictions),
    }, indent=2))


if __name__ == "__main__":
    main()
