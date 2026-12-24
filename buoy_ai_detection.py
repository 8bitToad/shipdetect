"""Optional YOLO inference for buoy-specific models."""

from pathlib import Path

from buoy_detection import BUOY_COLOR_SPECS, BuoyDetection


class BuoyModelDetector:
    """Run a model trained only on the five competition buoy classes."""

    def __init__(self, model_path):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "AI detection requires ultralytics; install requirements.txt"
            ) from exc

        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Buoy model not found: {path}")

        self.model = YOLO(str(path))
        self.class_names = {int(index): str(name).lower() for index, name in self.model.names.items()}
        unknown = set(self.class_names.values()) - set(BUOY_COLOR_SPECS)
        missing = set(BUOY_COLOR_SPECS) - set(self.class_names.values())
        if unknown or missing:
            expected = ", ".join(BUOY_COLOR_SPECS)
            raise ValueError(f"Buoy model classes must be exactly: {expected}")

    def detect(self, frame, colors=None, confidence=0.25, image_size=640):
        """Return classified model detections above the confidence threshold."""
        selected = tuple(BUOY_COLOR_SPECS) if colors is None else tuple(dict.fromkeys(colors))
        unknown_colors = set(selected) - set(BUOY_COLOR_SPECS)
        if unknown_colors:
            raise ValueError(f"unknown buoy colors: {', '.join(sorted(unknown_colors))}")
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")

        class_ids = [
            index for index, name in self.class_names.items() if name in selected
        ]
        result = self.model.predict(
            source=frame,
            classes=class_ids,
            conf=confidence,
            imgsz=image_size,
            verbose=False,
        )[0]
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            class_name = self.class_names[int(box.cls[0])]
            score = float(box.conf[0])
            detections.append(
                BuoyDetection(
                    color=class_name,
                    role=BUOY_COLOR_SPECS[class_name]["role"],
                    box=(x1, y1, max(0, x2 - x1), max(0, y2 - y1)),
                    confidence=score,
                )
            )
        return detections
