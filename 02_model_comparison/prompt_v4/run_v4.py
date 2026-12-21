"""Run the V4 prompt on the frozen benchmark using the historical Qwen pipeline."""

import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from time import monotonic


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prompt_rescore_v5"))
from backfill import BASELINE, FROZEN, known_keys

sys.path.insert(0, str(FROZEN))
from score import GROUND_TRUTH_SHA256, load_ground_truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()

    base = Path.cwd() / BASELINE
    archive_path = base / "union14_full/run_config.json"
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    previous = json.loads((base / "visible_v1_qwen/prompt_ablation/V3/run_config.json").read_text(encoding="utf-8"))
    settings = ("model_commit", "clip_frames", "interval_s", "jpeg_quality")
    if args.model.name != previous["model_commit"] or any(previous[k] != archive[k] for k in settings):
        parser.error("The archived images and local model must match V3 settings.")

    helper_path = base / "visible_v1_qwen/prompt_independent_last_frame/rerun_qwen.py"
    spec = importlib.util.spec_from_file_location("historic_qwen", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    if not helper.torch.cuda.is_available():
        parser.error("CUDA is unavailable.")

    prompt = (HERE / "prompt.txt").read_text(encoding="utf-8").rstrip("\n")
    helper.benchmark.PROMPT = prompt
    anchors = load_ground_truth().keys()
    groups = {video: [w for w in helper.build_windows(video, archive["video_metadata"][video], archive["clip_frames"])
                      if (video, w[1]) in anchors] for video in previous["video_names"]}
    if {(video, w[1]) for video, group in groups.items() for w in group} != anchors:
        raise ValueError("Archived inputs differ from the frozen frame list.")

    config_path = HERE / "run_config.json"
    output = HERE / "predictions.csv"
    batch_size = previous["batch_size"]
    config = {
        "model": previous["model"], **{key: previous[key] for key in settings},
        "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt": prompt, "gt_sha256": GROUND_TRUTH_SHA256, "batch_size": batch_size,
        "expected_windows": len(anchors), "torch": str(helper.torch.__version__),
        "transformers": helper.version("transformers"), "qwen_vl_utils": helper.version("qwen-vl-utils"),
        "archived_inputs_config_sha256": sha256(archive_path.read_bytes()).hexdigest(),
    }
    if config_path.is_file():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Existing V4 run uses a different configuration.")
    elif output.is_file():
        raise ValueError("Existing V4 predictions have no configuration.")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    completed = known_keys(output)
    if not completed <= anchors:
        raise ValueError("Existing V4 predictions contain a frame outside the frozen table.")
    if completed == anchors:
        print("All V4 predictions are already available.", flush=True)
        return

    model, processor, load_seconds = helper.load_model(str(args.model))
    processor.tokenizer.padding_side = "left"
    print(f"V4: loaded in {load_seconds:.2f} s; resuming {len(completed)}/{len(anchors)}", flush=True)
    start = monotonic()
    empty = not output.is_file() or output.stat().st_size == 0
    with output.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=helper.FIELDS)
        if empty:
            writer.writeheader()
        for video, group in groups.items():
            pending = [window for window in group if (video, window[1]) not in completed]
            meta = archive["video_metadata"][video]
            fps = meta["fps"] / meta["stride_frames"]
            for offset in range(0, len(pending), batch_size):
                batch = pending[offset:offset + batch_size]
                replies = helper.answers_with_retry(model, processor, batch, fps)
                for window, reply in zip(batch, replies, strict=True):
                    row = helper.make_row(window, reply)
                    if row["status"] != "ok":
                        row = helper.make_row(window, helper.infer(model, processor, window[3], fps)[0])
                        if row["status"] != "ok":
                            raise ValueError(f"Invalid V4 answer at {video}, frame {window[1]}")
                    writer.writerow(row)
                    completed.add((video, window[1]))
                handle.flush()
                if len(completed) % 64 < len(batch) or offset + len(batch) == len(pending):
                    print(f"V4 {len(completed)}/{len(anchors)} | {video} | {monotonic() - start:.0f} s", flush=True)
    if completed != anchors:
        raise ValueError("Incomplete V4 run.")
    result = {"completed_windows": len(completed), "failed_or_invalid": 0,
              "inference_time_this_process_s": round(monotonic() - start, 3)}
    (HERE / "completion.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
