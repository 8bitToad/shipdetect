import argparse
from datetime import datetime, timezone
from pathlib import Path

import cv2

from buoy_ai_detection import BuoyModelDetector
from buoy_detection import BUOY_COLOR_SPECS, detect_buoys


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Detect competition buoys by their RAL 3020, 1026, 9005, 2004, "
            "and 6037 colors."
        )
    )
    parser.add_argument(
        "source",
        nargs="?",
        help="image/video path or webcam index (default: Pi camera if available, else webcam 0)",
    )
    parser.add_argument(
        "--min-buoy-area", type=int, default=40,
        help="minimum color-region area in pixels to mark as a buoy (default: 40)",
    )
    parser.add_argument(
        "--colors",
        nargs="+",
        choices=tuple(BUOY_COLOR_SPECS),
        help="detect only selected colors (default: all competition colors)",
    )
    parser.add_argument(
        "--model",
        help="path to a YOLO model trained on red/yellow/orange/green/black buoys",
    )
    parser.add_argument(
        "--conf", type=float, default=0.25,
        help="minimum AI confidence from 0 to 1 (default: 0.25)",
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="AI inference image size (default: 640)",
    )
    parser.add_argument(
        "--record",
        help="write timestamped annotated frames to this MP4 file",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.min_buoy_area < 1:
        raise SystemExit("--min-buoy-area must be at least 1")
    if not 0 <= args.conf <= 1:
        raise SystemExit("--conf must be between 0 and 1")
    if args.imgsz < 32:
        raise SystemExit("--imgsz must be at least 32")

    try:
        detector = BuoyModelDetector(args.model) if args.model else None
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    cap = None
    camera = None
    writer = None
    record_fps = 30.0

    def annotate(frame, add_timestamp=False):
        if detector:
            detections = detector.detect(
                frame,
                colors=args.colors,
                confidence=args.conf,
                image_size=args.imgsz,
            )
        else:
            detections = detect_buoys(
                frame,
                min_area=args.min_buoy_area,
                colors=args.colors,
            )
        for detection in detections:
            x, y, width, height = detection.box
            spec = BUOY_COLOR_SPECS[detection.color]
            annotation_color = tuple(reversed(spec["rgb"]))
            confidence_text = (
                f" {detection.confidence:.0%}" if detection.confidence is not None else ""
            )
            label = f"{detection.role}: {detection.color} ({spec['ral']}){confidence_text}"
            cv2.rectangle(
                frame, (x, y), (x + width, y + height), annotation_color, 2
            )
            cv2.putText(
                frame, label, (x, max(y - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, annotation_color, 2,
            )
        if not detections:
            cv2.putText(
                frame, "No buoys detected", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2,
            )
        if add_timestamp:
            timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            cv2.putText(
                frame, timestamp, (12, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )
        return frame

    source = args.source
    record_path = Path(args.record).expanduser() if args.record else None
    if record_path and record_path.suffix.lower() != ".mp4":
        raise SystemExit("--record output must use the .mp4 extension")
    if record_path:
        record_path.parent.mkdir(parents=True, exist_ok=True)
    if source and Path(source).suffix.lower() in IMAGE_SUFFIXES:
        if record_path:
            raise SystemExit("--record requires a camera or video source, not a still image")
        image_path = Path(source).expanduser()
        image = cv2.imread(str(image_path))
        if image is None:
            raise SystemExit(f"Could not open image: {image_path}")
        cv2.imshow("Competition Buoy Detection", annotate(image))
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

    if cap is not None:
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if source_fps >= 1:
            record_fps = source_fps

    try:
        while True:
            ok, frame = read_frame()
            if not ok:
                break
            annotated = annotate(frame, add_timestamp=record_path is not None)
            cv2.imshow("Competition Buoy Detection", annotated)
            if record_path is not None:
                if writer is None:
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        str(record_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        record_fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise SystemExit(f"Could not create recording: {record_path}")
                writer.write(annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()
        if camera is not None:
            camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
