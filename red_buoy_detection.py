"""Color-based red buoy detection for BGR camera frames."""

import cv2
import numpy as np


def detect_red_buoys(frame, min_area=40):
    """Return bounding boxes for sufficiently large red regions in a BGR frame."""
    if min_area < 1:
        raise ValueError("min_area must be at least 1")

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_red = cv2.inRange(hsv, np.array((0, 80, 50)), np.array((10, 255, 255)))
    upper_red = cv2.inRange(hsv, np.array((170, 80, 50)), np.array((179, 255, 255)))
    mask = cv2.bitwise_or(lower_red, upper_red)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
    )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [
        cv2.boundingRect(contour)
        for contour in contours
        if cv2.contourArea(contour) >= min_area
    ]
