from pathlib import Path
import subprocess
import sys
import unittest

import cv2
import numpy as np

from buoy_ai_detection import BuoyModelDetector
from buoy_detection import BUOY_COLOR_SPECS, detect_buoys, detect_red_buoys
from train_buoy_model import validate_dataset_config


def draw_buoy(frame, center, bgr, scale=1.0):
    center_x, center_y = center
    points = np.array([
        (center_x, center_y - 32 * scale),
        (center_x + 8 * scale, center_y - 25 * scale),
        (center_x + 14 * scale, center_y - 5 * scale),
        (center_x + 20 * scale, center_y + 13 * scale),
        (center_x + 14 * scale, center_y + 28 * scale),
        (center_x, center_y + 32 * scale),
        (center_x - 14 * scale, center_y + 28 * scale),
        (center_x - 20 * scale, center_y + 13 * scale),
        (center_x - 14 * scale, center_y - 5 * scale),
        (center_x - 8 * scale, center_y - 25 * scale),
    ], dtype=np.int32)
    cv2.fillPoly(frame, [points], bgr)


class DetectBuoysTests(unittest.TestCase):
    def test_cli_has_only_buoy_options(self):
        script = Path(__file__).resolve().parents[1] / "buoy_detect.py"
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertIn("--min-buoy-area", result.stdout)
        self.assertIn("--colors", result.stdout)
        self.assertIn("--model", result.stdout)
        self.assertIn("--conf", result.stdout)
        self.assertIn("--record", result.stdout)
        self.assertNotIn("--all-classes", result.stdout)

    def test_detects_all_five_ral_buoy_colors(self):
        frame = np.full((140, 440, 3), 255, dtype=np.uint8)
        rgb_colors = {color: spec["rgb"] for color, spec in BUOY_COLOR_SPECS.items()}
        centers = ((40, 70), (130, 70), (220, 70), (310, 70), (400, 70))
        for (color, rgb), center in zip(rgb_colors.items(), centers):
            draw_buoy(frame, center, tuple(reversed(rgb)))

        detections = detect_buoys(frame)

        self.assertEqual({detection.color for detection in detections}, set(rgb_colors))
        self.assertEqual(len(detections), 5)
        self.assertEqual(
            {detection.role for detection in detections if detection.color == "red"},
            {"Course boundary"},
        )
        self.assertEqual(
            {detection.role for detection in detections if detection.color == "yellow"},
            {"Obstacle"},
        )

    def test_detects_red_regions_and_ignores_other_colors_and_tiny_noise(self):
        frame = np.full((120, 160, 3), 128, dtype=np.uint8)
        draw_buoy(frame, (40, 60), (5, 6, 204), scale=0.5)
        draw_buoy(frame, (110, 60), (255, 0, 0), scale=0.5)
        cv2.circle(frame, (80, 60), 1, (5, 6, 204), -1)

        boxes = detect_red_buoys(frame)

        self.assertEqual(len(boxes), 1)
        x, y, width, height = boxes[0]
        self.assertLessEqual(x, 40)
        self.assertLessEqual(y, 60)
        self.assertGreaterEqual(x + width, 40)
        self.assertGreaterEqual(y + height, 60)

    def test_red_filter_tolerates_common_camera_reds(self):
        frame = np.full((100, 180, 3), 255, dtype=np.uint8)
        draw_buoy(frame, (45, 50), (5, 6, 204), scale=0.7)
        draw_buoy(frame, (135, 50), (0, 0, 255), scale=0.7)

        detections = detect_buoys(frame, colors=("red",))

        self.assertEqual(len(detections), 2)
        self.assertTrue(all(detection.color == "red" for detection in detections))

    def test_camera_tolerant_red_filter_accepts_exposure_variation(self):
        frame = np.full((100, 180, 3), 255, dtype=np.uint8)
        cv2.rectangle(frame, (20, 35), (70, 65), (18, 20, 175), -1)

        detections = detect_buoys(frame, colors=("red",))

        self.assertEqual(len(detections), 1)

    def test_filters_to_requested_colors(self):
        frame = np.full((100, 180, 3), 255, dtype=np.uint8)
        draw_buoy(frame, (45, 50), (5, 6, 204), scale=0.7)
        draw_buoy(frame, (135, 50), (57, 143, 0), scale=0.7)

        detections = detect_buoys(frame, colors=("green",))

        self.assertEqual([detection.color for detection in detections], ["green"])

    def test_ai_detector_converts_model_boxes_to_buoy_detections(self):
        class Scalar:
            def __init__(self, value):
                self.value = value

            def __int__(self):
                return int(self.value)

            def __float__(self):
                return float(self.value)

        class Box:
            xyxy = [np.array([10, 20, 40, 80])]
            cls = [Scalar(0)]
            conf = [Scalar(0.91)]

        result = type("Result", (), {"boxes": [Box()]})()
        model = type("Model", (), {
            "predict": lambda self, **kwargs: [result]
        })()
        detector = BuoyModelDetector.__new__(BuoyModelDetector)
        detector.model = model
        detector.class_names = {index: name for index, name in enumerate(BUOY_COLOR_SPECS)}

        detections = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))

        self.assertEqual(detections[0].color, "red")
        self.assertEqual(detections[0].box, (10, 20, 30, 60))
        self.assertAlmostEqual(detections[0].confidence, 0.91)

    def test_pdf_buoy_dimensions_and_shapes_are_exact(self):
        for color in ("red", "yellow"):
            spec = BUOY_COLOR_SPECS[color]
            self.assertEqual(spec["shape"], "pear")
            self.assertEqual(spec["diameter_mm"], 300)
            self.assertEqual(spec["height_mm"], 500)
            self.assertTrue(spec["has_flag"])
        for color in ("black", "orange", "green"):
            spec = BUOY_COLOR_SPECS[color]
            self.assertEqual(spec["shape"], "cylindrical")
            self.assertEqual(spec["diameter_mm"], 640)
            self.assertEqual(spec["height_mm"], 950)
            self.assertFalse(spec["has_flag"])
        self.assertEqual(BUOY_COLOR_SPECS["red"]["rgb"], (204, 6, 5))
        self.assertEqual(BUOY_COLOR_SPECS["yellow"]["ral"], "RAL 1026")
        self.assertEqual(BUOY_COLOR_SPECS["yellow"]["rgb"], (255, 255, 0))
        self.assertEqual(BUOY_COLOR_SPECS["orange"]["rgb"], (244, 70, 17))
        self.assertEqual(BUOY_COLOR_SPECS["green"]["rgb"], (0, 143, 57))
        self.assertEqual(BUOY_COLOR_SPECS["black"]["rgb"], (10, 10, 10))

    def test_validates_buoy_dataset_class_order(self):
        config = {
            "train": "images/train",
            "val": "images/val",
            "names": list(BUOY_COLOR_SPECS),
        }
        validate_dataset_config(config, "data.yaml")
        config["names"] = ["buoy"]
        with self.assertRaises(ValueError):
            validate_dataset_config(config, "data.yaml")

    def test_rejects_invalid_arguments(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            detect_buoys(frame, min_area=0)
        with self.assertRaises(ValueError):
            detect_buoys(frame, colors=("blue",))
        with self.assertRaises(ValueError):
            detect_buoys(frame, colors=())
        with self.assertRaises(ValueError):
            detect_buoys(frame, color_tolerance=-1)
        with self.assertRaises(ValueError):
            detect_buoys(np.zeros((10, 10), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
