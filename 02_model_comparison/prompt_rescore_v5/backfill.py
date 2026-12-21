"""Fill missing frozen anchors using the archived Qwen inputs and prompts."""

import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from time import monotonic


EXPERIMENT = Path(__file__).resolve().parent
FROZEN = EXPERIMENT.parent / "eval_frozen_v5"
BASELINE = Path("Qwen3-VL_fire_baseline_all14.2/Qwen3-VL_fire_baseline_all14/qwen_fire_baseline")
VARIANTS = ("v2-A", "v2-B", "v2-C")


def known_keys(path):
    found = set()
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["video"], int(row["frame"]))
                if key in found or row.get("status") != "ok" or any(row.get(k) not in ("0", "1") for k in ("pred_smoke", "pred_fire")):
                    raise ValueError(f"Invalid supplemental or historical prediction at {key} in {path}")
                found.add(key)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    base = args.data_root.resolve() / BASELINE
    archive = json.loads((base / "union14_full/run_config.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(FROZEN))
    from score import load_ground_truth, GROUND_TRUTH_SHA256

    anchors = load_ground_truth()
    # The original ablation used these same inference helpers and JPEG inputs.
    sys.path.insert(0, str(base))
    helper_path = base / "visible_v1_qwen/prompt_independent_last_frame/rerun_qwen.py"
    spec = importlib.util.spec_from_file_location("historic_qwen", helper_path)
    helper = importlib.util.module_from_spec(spec)
    if Path.cwd().resolve() != args.data_root.resolve():
        parser.error("Run from the data root so the historical helper can find its archived inputs.")
    spec.loader.exec_module(helper)
    if not helper.torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    if args.model.name != archive["model_commit"]:
        parser.error("Use the same model revision as the archived runs.")

    videos = {video for video, _ in anchors}
    windows = {}
    for video, meta in archive["video_metadata"].items():
        if video in videos:
            windows[video] = [window for window in helper.build_windows(video, meta, archive["clip_frames"])
                              if (video, window[1]) in anchors]
    if {(v, w[1]) for v, ws in windows.items() for w in ws} != anchors.keys():
        raise ValueError("Frozen anchor set and archived JPEG windows differ.")

    out = EXPERIMENT / "backfill"
    out.mkdir(exist_ok=True)
    provenance = out / "config.json"
    tasks = []
    for variant in VARIANTS:
        old = base / "visible_v1_qwen/prompt_ablation" / variant
        config = json.loads((old / "run_config.json").read_text(encoding="utf-8"))
        original = old / "predictions.csv"
        existing = known_keys(original) & anchors.keys()
        destination = out / f"{variant}.csv"
        completed = known_keys(destination)
        if not completed <= anchors.keys() - existing:
            raise ValueError(f"Unexpected or already archived frame in {destination}")
        if any(config[key] != archive[key] for key in ("model_commit", "clip_frames", "interval_s", "jpeg_quality")):
            raise ValueError(f"Archived setup differs for {variant}")
        if sha256(config["prompt"].encode()).hexdigest() != config["prompt_sha256"]:
            raise ValueError(f"Prompt checksum mismatch for {variant}")
        tasks.append((variant, config, original, existing, destination, completed))
    config_data = {"gt_sha256": GROUND_TRUTH_SHA256, "model_revision": args.model.name,
                   "torch": str(helper.torch.__version__), "transformers": helper.version("transformers"),
                   "qwen_vl_utils": helper.version("qwen-vl-utils"),
                   "runs": {v: {"source_sha256": sha256(p.read_bytes()).hexdigest(),
                                "prompt_sha256": c["prompt_sha256"], "batch_size": c["batch_size"],
                                "needed": len(anchors) - len(existing)} for v, c, p, existing, _, _ in tasks}}
    if provenance.is_file() and json.loads(provenance.read_text(encoding="utf-8")) != config_data:
        raise ValueError("Saved backfill configuration differs from the current inputs.")
    if not provenance.is_file():
        provenance.write_text(json.dumps(config_data, indent=2), encoding="utf-8")

    if all(len(existing) + len(completed) == len(anchors) for _, _, _, existing, _, completed in tasks):
        print("All missing predictions already saved.", flush=True)
        return
    model, processor, seconds = helper.load_model(str(args.model))
    processor.tokenizer.padding_side = "left"
    print(f"Loaded archived model in {seconds:.2f} s", flush=True)

    for variant, config, _, existing, destination, completed in tasks:
        helper.benchmark.PROMPT = config["prompt"]
        start = monotonic()
        target = len(anchors) - len(existing)
        print(f"{variant}: reuse {len(existing)}, resume {len(completed)}, need {target}", flush=True)
        batch_size = config["batch_size"]
        empty = not destination.is_file() or destination.stat().st_size == 0
        with destination.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=helper.FIELDS)
            if empty:
                writer.writeheader()
            for video, group in windows.items():
                pending = [w for w in group if (video, w[1]) not in existing | completed]
                meta = archive["video_metadata"][video]
                fps = meta["fps"] / meta["stride_frames"]
                for offset in range(0, len(pending), batch_size):
                    batch = pending[offset:offset + batch_size]
                    replies = helper.answers_with_retry(model, processor, batch, fps)
                    for window, answer in zip(batch, replies, strict=True):
                        row = helper.make_row(window, answer)
                        if row["status"] != "ok":
                            row = helper.make_row(window, helper.infer(model, processor, window[3], fps)[0])
                        if row["status"] != "ok":
                            raise ValueError(f"Unparseable model response for {variant}, {video}, frame {window[1]}")
                        writer.writerow(row)
                        completed.add((video, window[1]))
                    handle.flush()
                    if len(completed) % 64 < len(batch) or offset + len(batch) == len(pending):
                        print(f"{variant} {len(completed)}/{target} | {video} | {monotonic() - start:.0f} s", flush=True)
        if len(completed) != target:
            raise ValueError(f"Incomplete supplement for {variant}")


if __name__ == "__main__":
    main()
