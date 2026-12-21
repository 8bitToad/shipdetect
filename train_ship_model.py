"""Fine-tune a small YOLO detector to find ships as one class."""

import argparse
from pathlib import Path

try:
    import yaml
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit(
        "Missing dependencies. Activate the project environment and install "
        "requirements.txt first."
    ) from exc


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8n on a labeled ship dataset in YOLO format."
    )
    parser.add_argument(
        "--data", required=True,
        help="path to the dataset's data.yaml (must define train and val splits)",
    )
    parser.add_argument(
        "--model", default="yolov8n.pt",
        help="starting weights (default: yolov8n.pt in the project folder)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--device", default=None,
        help="training device, e.g. 0 for an NVIDIA GPU or cpu (default: auto)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data).expanduser().resolve()
    if not data_path.is_file():
        raise SystemExit(f"Dataset config not found: {data_path}")

    with data_path.open(encoding="utf-8") as data_file:
        dataset = yaml.safe_load(data_file) or {}
    if not dataset.get("train") or not dataset.get("val"):
        raise SystemExit(
            f"{data_path} must define both 'train' and 'val'. "
            "Create a train/validation split when exporting the dataset."
        )

    model_path = Path(args.model).expanduser()
    if not model_path.is_absolute():
        model_path = PROJECT_DIR / model_path
    if not model_path.is_file():
        raise SystemExit(f"Starting weights not found: {model_path}")
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")
    if args.imgsz < 32:
        raise SystemExit("--imgsz must be at least 32")

    model = YOLO(str(model_path))
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        single_cls=True,
        device=args.device,
        project=str(PROJECT_DIR / "runs" / "detect"),
        name="ship",
        exist_ok=True,
        patience=15,
    )
    weights_dir = PROJECT_DIR / "runs" / "detect" / "ship" / "weights"
    best_weights = weights_dir / "best.pt"
    for weights_path in (best_weights, weights_dir / "last.pt"):
        trained_model = YOLO(str(weights_path))
        trained_model.model.names = {0: "ship"}
        trained_model.save(weights_path)
        if weights_path == best_weights:
            trained_model.save(PROJECT_DIR / "ship_model.pt")
    print(f"\nTraining finished. Weights: {best_weights}")


if __name__ == "__main__":
    main()
