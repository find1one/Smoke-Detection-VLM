import argparse
from contextlib import closing
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Verify the D-Fire checkpoint on one frame.")
    parser.add_argument("source", type=Path, help="Local image or video (first frame only).")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"Input file does not exist: {args.source}")

    weights = Path(__file__).resolve().parent / "weights" / "best.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)

    model = YOLO(str(weights))
    names = model.names
    print(f"model.names = {names}")
    if names != {0: "smoke", 1: "fire"} or model.task != "detect":
        raise RuntimeError("Unexpected class mapping or model task")

    predictions = model.predict(
        source=str(args.source.resolve()),
        imgsz=640,
        conf=0.25,
        device="cpu",
        stream=True,
        save=False,
        verbose=False,
    )
    with closing(predictions):
        result = next(predictions, None)
    if result is None or result.boxes is None:
        raise RuntimeError("No detection result was returned")

    boxes = result.boxes
    print(f"Detections: {len(boxes)}")
    for class_id, conf, xyxy in zip(
        boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True
    ):
        coords = ", ".join(f"{value:.1f}" for value in xyxy)
        print(f"{names[int(class_id)]}  confidence={conf:.4f}  xyxy=({coords})")


if __name__ == "__main__":
    main()
