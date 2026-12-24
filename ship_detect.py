import argparse
from pathlib import Path

import cv2
from red_buoy_detection import detect_red_buoys


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect red buoy candidates in images, videos, and camera feeds."
    )
    parser.add_argument(
        "source",
        nargs="?",
        help="image/video path or webcam index (default: Pi camera if available, else webcam 0)",
    )
    parser.add_argument(
        "--min-buoy-area", type=int, default=40,
        help="minimum red region area in pixels to mark as a buoy (default: 40)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.min_buoy_area < 1:
        raise SystemExit("--min-buoy-area must be at least 1")

    cap = None
    camera = None

    def annotate(frame):
        buoy_boxes = detect_red_buoys(frame, min_area=args.min_buoy_area)
        for x, y, width, height in buoy_boxes:
            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 0, 255), 2)
            cv2.putText(
                frame, "Red buoy", (x, max(y - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
            )
        if not buoy_boxes:
            cv2.putText(
                frame, "No red buoys detected", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2,
            )
        return frame

    source = args.source
    if source and Path(source).suffix.lower() in IMAGE_SUFFIXES:
        image_path = Path(source).expanduser()
        image = cv2.imread(str(image_path))
        if image is None:
            raise SystemExit(f"Could not open image: {image_path}")
        cv2.imshow("Red Buoy Detection", annotate(image))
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
            cv2.imshow("Red Buoy Detection", annotate(frame))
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
