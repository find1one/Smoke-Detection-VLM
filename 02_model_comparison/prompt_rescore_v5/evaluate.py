"""Align old predictions to gt_v5.csv and compare all prompts on identical frames."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval_frozen_v5"))
from score import GROUND_TRUTH_SHA256, load_ground_truth, rate, score, union

BASELINE = Path("Qwen3-VL_fire_baseline_all14.2/Qwen3-VL_fire_baseline_all14/qwen_fire_baseline")
PRED_FIELDS = ("video_id", "frame_id", "pred_smoke", "pred_flame")
FIELDS = ("precision", "recall", "f1", "fpr", "N")


def historical_sources(data_root):
    base = data_root / BASELINE
    visible = base / "visible_v1_qwen"
    grouped = {
        "original": [base / "union14_full/predictions.csv"],
        "independent": [visible / "prompt_independent_last_frame/predictions.csv"],
    }
    for variant in ("v2-A", "v2-B", "v2-C"):
        grouped[variant] = [visible / "prompt_ablation" / variant / "predictions.csv"]
        supplement = HERE / "backfill" / f"{variant}.csv"
        if supplement.is_file():
            grouped[variant].append(supplement)
    grouped["v3"] = [visible / "prompt_ablation/V3/predictions.csv"]
    return grouped


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        if path.suffix.lower() == ".csv":
            yield from csv.DictReader(handle)
        elif path.suffix.lower() == ".json":
            data = json.load(handle)
            rows = data.get("predictions") if isinstance(data, dict) else data
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise ValueError(f"{path}: expected an array of prediction objects")
            yield from rows
        else:
            raise ValueError(f"{path}: expected a CSV or JSON file")


def binary(value):
    if type(value) in (bool, int) and value in (0, 1):
        return str(int(value))
    if isinstance(value, str):
        return {"0": "0", "1": "1", "true": "1", "false": "0"}.get(value.strip().lower())
    return None


def prediction_from_raw(value):
    if isinstance(value, str):
        value = value.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", value, flags=re.DOTALL | re.IGNORECASE)
        try:
            value = json.loads(fenced.group(1) if fenced else value)
        except ValueError:
            return None, None
    if not isinstance(value, dict):
        return None, None
    return binary(value.get("smoke")), binary(value.get("flame", value.get("fire")))


def align(sources, labels):
    predictions = {}
    source_reports = []
    invalid = set()
    for source in sources:
        kept = extra = unreadable = 0
        seen = set()
        for number, row in enumerate(read_rows(source), 2):
            video = row.get("video_id", row.get("video"))
            frame = str(row.get("frame_id", row.get("frame")))
            if not isinstance(video, str) or not video or not re.fullmatch(r"[0-9]+", frame) or int(frame) < 1:
                raise ValueError(f"{source}:{number}: missing or invalid video/frame ID")
            key = video, int(frame)
            if key not in labels:
                extra += 1
                continue
            if key in seen:
                raise ValueError(f"{source}:{number}: repeated frozen frame {key}")
            seen.add(key)
            smoke = binary(row.get("pred_smoke", row.get("smoke_pred")))
            flame = binary(row.get("pred_flame", row.get("pred_fire", row.get("flame_pred"))))
            if smoke is None or flame is None or row.get("status") not in (None, "ok"):
                raw = row.get("raw", row)
                smoke, flame = prediction_from_raw(raw)
            if smoke is None or flame is None:
                unreadable += 1
                invalid.add(key)
                continue
            pred = smoke, flame, union(smoke, flame)
            if key in predictions and predictions[key] != pred:
                raise ValueError(f"Different historical predictions for {key} in {source}")
            predictions[key] = pred
            kept += 1
        source_reports.append({"path": str(source), "sha256": sha256(source.read_bytes()).hexdigest(),
                               "kept": kept, "outside_frozen_table": extra, "unreadable": unreadable})
    missing = sorted(labels.keys() - predictions.keys())
    return predictions, {"sources": source_reports, "covered": len(predictions), "missing": missing,
                         "unreadable_unresolved": sorted(invalid - predictions.keys())}


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def key_hash(keys):
    encoded = json.dumps(list(keys), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def evaluate(runs, destination, audit_only):
    labels = load_ground_truth()
    destination.mkdir(parents=True, exist_ok=True)
    alignment = {}
    predictions_by_run = {}
    for prompt, sources in runs.items():
        predictions, audit = align(sources, labels)
        predictions_by_run[prompt] = predictions
        alignment[prompt] = audit
        write_csv(destination / f"{prompt}_aligned.csv", PRED_FIELDS,
                  [(*key, *predictions[key][:2]) for key in labels if key in predictions])

    (destination / "alignment.json").write_text(json.dumps({"gt_sha256": GROUND_TRUTH_SHA256, "prompts": alignment},
                                                            indent=2, ensure_ascii=False), encoding="utf-8")
    for prompt, status in alignment.items():
        print(f"{prompt}: {status['covered']}/{len(labels)} aligned; missing {len(status['missing'])}")
    if audit_only:
        return
    if any(audit["missing"] for audit in alignment.values()):
        raise ValueError("Some prompts are incomplete. See alignment.json for the missing frame IDs.")

    target_names = ("smoke", "flame", "union")
    eligible_keys = {target: tuple(key for key, truth in labels.items() if truth[i] != "U")
                     for i, target in enumerate(target_names)}
    results = {}
    for name, predictions in predictions_by_run.items():
        if predictions.keys() != labels.keys():
            raise ValueError(f"Frozen frame identity check failed for {name}")
        values = score(labels, predictions)
        for target, metrics in values.items():
            metrics["fpr"] = rate(metrics["FP"], metrics["FP"] + metrics["TN"])
            metrics["N"] = metrics["scored"]
            if metrics["N"] != len(eligible_keys[target]):
                raise ValueError(f"Effective N mismatch for {name} {target}")
        results[name] = values
    comparison = destination / "comparison.csv"
    write_csv(comparison, ["prompt", *(f"{target}_{metric}" for target in target_names for metric in FIELDS)],
              [[name, *(metrics[target][metric] for target in target_names for metric in FIELDS)]
               for name, metrics in results.items()])
    check = {target: {"N": len(keys), "eligible_key_sha256": key_hash(keys)} for target, keys in eligible_keys.items()}
    report = {"gt_sha256": GROUND_TRUTH_SHA256, "frozen_frame_count": len(labels), "frozen_key_sha256": key_hash(labels),
              "eligible_frames": check, "all_prompts_match_frozen_keys": True, "all_prompts_match_N_per_target": True,
              "metrics": results}
    (destination / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Verified frame identity and N for every prompt. Wrote {comparison}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="0sp folder used for the six historical prompt variants")
    parser.add_argument("--prompt", action="append", metavar="NAME=PATH", help="CSV/JSON source; repeat a name to merge multiple sources")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--audit-only", action="store_true", help="Save normalized rows and missing keys without scoring")
    args = parser.parse_args()
    if bool(args.data_root) == bool(args.prompt):
        parser.error("Pass exactly one of --data-root or one or more --prompt inputs.")
    runs = historical_sources(args.data_root.resolve()) if args.data_root else {}
    for source in args.prompt or ():
        name, separator, file = source.partition("=")
        if not separator or not file or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            parser.error("Use --prompt NAME=PATH with an alphanumeric name, hyphens, or underscores.")
        runs.setdefault(name, []).append(Path(file).resolve())
    try:
        evaluate(runs, args.output.resolve(), args.audit_only)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
