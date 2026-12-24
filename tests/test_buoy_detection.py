from pathlib import Path
import subprocess
import sys
import unittest

import cv2
import numpy as np

from red_buoy_detection import detect_red_buoys


class DetectRedBuoysTests(unittest.TestCase):
    def test_cli_is_buoy_only_and_does_not_need_the_ship_model(self):
        script = Path(__file__).resolve().parents[1] / "ship_detect.py"
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertIn("--min-buoy-area", result.stdout)
        self.assertNotIn("--model", result.stdout)
        self.assertNotIn("--conf", result.stdout)
        self.assertNotIn("--all-classes", result.stdout)

    def test_detects_red_regions_and_ignores_other_colors_and_tiny_noise(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.circle(frame, (40, 60), 12, (0, 0, 255), -1)
        cv2.circle(frame, (110, 60), 12, (255, 0, 0), -1)
        cv2.circle(frame, (80, 60), 1, (0, 0, 255), -1)

        boxes = detect_red_buoys(frame)

        self.assertEqual(len(boxes), 1)
        x, y, width, height = boxes[0]
        self.assertLessEqual(x, 40)
        self.assertLessEqual(y, 60)
        self.assertGreaterEqual(x + width, 40)
        self.assertGreaterEqual(y + height, 60)

    def test_detects_red_near_both_ends_of_hsv_hue_range(self):
        frame = np.zeros((100, 140, 3), dtype=np.uint8)
        for center, hue in (((35, 50), 2), ((100, 50), 178)):
            hsv_pixel = np.uint8([[[hue, 255, 255]]])
            bgr_color = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0, 0]
            cv2.circle(frame, center, 10, tuple(int(value) for value in bgr_color), -1)

        self.assertEqual(len(detect_red_buoys(frame)), 2)

    def test_rejects_nonpositive_minimum_area(self):
        with self.assertRaises(ValueError):
            detect_red_buoys(np.zeros((10, 10, 3), dtype=np.uint8), min_area=0)


if __name__ == "__main__":
    unittest.main()
