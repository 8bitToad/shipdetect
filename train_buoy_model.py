"""Train a YOLO model to detect the five competition buoy colors."""

import argparse
from pathlib import Path

import yaml

from buoy_detection import BUOY_COLOR_SPECS


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8n on a labeled five-class buoy dataset."
    )
    parser.add_argument("--data", required=True, help="path to a YOLO data.yaml file")
    parser.add_argument("--model", default="yolov8n.pt", help="starting weights")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="training device, for example 0 or cpu")
    return parser.parse_args()


def validate_dataset_config(config, path):
    if not config.get("train") or not config.get("val"):
        raise ValueError(f"{path} must define train and val splits")

    names = config.get("names")
    if isinstance(names, dict):
        names = [names[index] for index in sorted(names)]
    if names != list(BUOY_COLOR_SPECS):
        expected = ", ".join(BUOY_COLOR_SPECS)
        raise ValueError(f"dataset classes must be ordered exactly as: {expected}")


def main():
    args = parse_args()
    data_path = Path(args.data).expanduser().resolve()
    if not data_path.is_file():
        raise SystemExit(f"Dataset config not found: {data_path}")
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")
    if args.imgsz < 32:
        raise SystemExit("--imgsz must be at least 32")
    if args.batch < 1:
        raise SystemExit("--batch must be at least 1")

    with data_path.open(encoding="utf-8") as data_file:
        try:
            config = yaml.safe_load(data_file) or {}
            validate_dataset_config(config, data_path)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Missing ultralytics. Install requirements.txt first.") from exc

    model_path = Path(args.model).expanduser()
    if not model_path.is_absolute():
        model_path = PROJECT_DIR / model_path
    if not model_path.exists() and model_path.name == "yolov8n.pt":
        model_path = Path("yolov8n.pt")

    model = YOLO(str(model_path))
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(PROJECT_DIR / "runs" / "buoy"),
        name="train",
        exist_ok=True,
        patience=20,
    )
    best_weights = PROJECT_DIR / "runs" / "buoy" / "train" / "weights" / "best.pt"
    print(f"\nBuoy model trained: {best_weights}")


if __name__ == "__main__":
    main()
