import argparse
from pathlib import Path

import cv2
from red_buoy_detection import detect_red_buoys

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Activate your project environment and run: "
        "pip install -r requirements.txt"
    ) from exc


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SHIP_LABELS = {"boat", "ship", "ships", "vessel", "watercraft"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect ships and red buoys in images, videos, and camera feeds."
    )
    parser.add_argument(
        "source",
        nargs="?",
        help="image/video path or webcam index (default: Pi camera if available, else webcam 0)",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO weights file (default: yolov8n.pt in this project folder)",
    )
    parser.add_argument(
        "--conf", type=float, default=0.15,
        help="minimum detection confidence from 0 to 1 (default: 0.15)",
    )
    parser.add_argument(
        "--imgsz", type=int, default=960,
        help="inference image size; lower this to 640 or 320 for the Pi (default: 960)",
    )
    parser.add_argument(
        "--all-classes", action="store_true",
        help="show all model classes for debugging instead of filtering to boat/ship labels",
    )
    parser.add_argument(
        "--min-buoy-area", type=int, default=40,
        help="minimum red region area in pixels to mark as a buoy (default: 40)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 <= args.conf <= 1:
        raise SystemExit("--conf must be between 0 and 1")
    if args.imgsz < 32:
        raise SystemExit("--imgsz must be at least 32")
    if args.min_buoy_area < 1:
        raise SystemExit("--min-buoy-area must be at least 1")

    model_path = Path(args.model).expanduser()
    if not model_path.is_absolute():
        model_path = Path(__file__).resolve().parent / model_path
    if not model_path.is_file():
        raise SystemExit(
            f"Model weights not found: {model_path}\n"
            "Put yolov8n.pt beside ship_detect.py or pass --model /path/to/weights.pt."
        )

    model = YOLO(str(model_path))
    names = model.names
    ship_classes = [
        class_id for class_id, label in names.items()
        if str(label).strip().lower() in SHIP_LABELS
    ]
    # A fine-tuned, single-class ship detector may use a custom class name.
    if not ship_classes and len(names) == 1:
        ship_classes = list(names)
    if not args.all_classes and not ship_classes:
        raise SystemExit(
            f"This model has no boat/ship/vessel class. Its labels are: {names}\n"
            "Use ship-trained weights with --model, or pass --all-classes to inspect all detections."
        )

    class_filter = None if args.all_classes else ship_classes
    cap = None
    camera = None

    def annotate(frame):
        buoy_boxes = detect_red_buoys(frame, min_area=args.min_buoy_area)
        predictions = model.predict(
            source=frame,
            classes=class_filter,
            conf=args.conf,
            imgsz=args.imgsz,
            verbose=False,
        )[0]
        for box in predictions.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            label = str(names[int(box.cls[0])])
            text = f"{label} {confidence:.0%}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame, text, (x1, max(y1 - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )
        for x, y, width, height in buoy_boxes:
            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 0, 255), 2)
            cv2.putText(
                frame, "Red buoy", (x, max(y - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
            )
        if len(predictions.boxes) == 0 and not buoy_boxes:
            cv2.putText(
                frame, "No ships or red buoys detected", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2,
            )
        return frame

    source = args.source
    if source and Path(source).suffix.lower() in IMAGE_SUFFIXES:
        image_path = Path(source).expanduser()
        image = cv2.imread(str(image_path))
        if image is None:
            raise SystemExit(f"Could not open image: {image_path}")
        cv2.imshow("Ship and Buoy Detection", annotate(image))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    if source is None or source.lower() == "picamera":
        try:
            from picamera2 import Picamera2
        except ImportError:
            if source and source.lower() == "picamera":
                raise SystemExit("Picamera2 is not installed; use webcam index 0 or run this on the Pi.")
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise SystemExit("Could not open webcam 0. Pass a video path or webcam index.")
            read_frame = cap.read
        else:
            camera = Picamera2()
            camera.configure(camera.create_preview_configuration(
                main={"size": (640, 480), "format": "RGB888"}
            ))
            camera.start()

            def read_frame():
                rgb_frame = camera.capture_array()
                return True, cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    else:
        try:
            camera_index = int(source)
        except ValueError:
            cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise SystemExit(f"Could not open source: {source}")
        read_frame = cap.read

    try:
        while True:
            ok, frame = read_frame()
            if not ok:
                break
            cv2.imshow("Ship and Buoy Detection", annotate(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if cap is not None:
            cap.release()
        if camera is not None:
            camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
