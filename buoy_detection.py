"""Color-based buoy detection for the competition's RAL buoy colors."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BuoyDetection:
    """A classified buoy candidate found in an image."""

    color: str
    role: str
    box: tuple[int, int, int, int]
    confidence: float | None = None


BUOY_COLOR_SPECS = {
    "red": {
        "ral": "RAL 3020",
        "role": "Course boundary",
        "rgb": (204, 6, 5),
        "shape": "pear",
        "diameter_mm": 300,
        "height_mm": 500,
        "has_flag": True,
        "hsv_ranges": (((0, 65, 35), (3, 255, 255)), ((176, 65, 35), (179, 255, 255))),
    },
    "yellow": {
        "ral": "RAL 1026",
        "role": "Obstacle",
        "rgb": (255, 255, 0),
        "shape": "pear",
        "diameter_mm": 300,
        "height_mm": 500,
        "has_flag": True,
        "hsv_ranges": (((18, 65, 45), (38, 255, 255)),),
    },
    "orange": {
        "ral": "RAL 2004",
        "role": "Target",
        "rgb": (244, 70, 17),
        "shape": "cylindrical",
        "diameter_mm": 640,
        "height_mm": 950,
        "has_flag": False,
        "hsv_ranges": (((4, 65, 40), (17, 255, 255)),),
    },
    "green": {
        "ral": "RAL 6037",
        "role": "Target",
        "rgb": (0, 143, 57),
        "shape": "cylindrical",
        "diameter_mm": 640,
        "height_mm": 950,
        "has_flag": False,
        "hsv_ranges": (((39, 45, 20), (100, 255, 255)),),
    },
    "black": {
        "ral": "RAL 9005",
        "role": "Target",
        "rgb": (10, 10, 10),
        "shape": "cylindrical",
        "diameter_mm": 640,
        "height_mm": 950,
        "has_flag": False,
        "hsv_ranges": (((0, 0, 0), (179, 255, 55)),),
    },
}


def _color_mask(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        mask = cv2.bitwise_or(
            mask, cv2.inRange(hsv, np.array(lower), np.array(upper))
        )
    return mask


def _matched_color_masks(frame, selected_colors, _tolerance):
    """Build broad HSV masks tolerant of camera exposure and water conditions."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return {
        color: _color_mask(hsv, BUOY_COLOR_SPECS[color]["hsv_ranges"])
        for color in selected_colors
    }


def detect_buoys(frame, min_area=40, colors=None, color_tolerance=12):
    """Return camera-tolerant competition color regions."""
    if min_area < 1:
        raise ValueError("min_area must be at least 1")
    if color_tolerance < 0:
        raise ValueError("color_tolerance cannot be negative")
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a three-channel BGR image")

    if colors is None:
        selected_colors = tuple(BUOY_COLOR_SPECS)
    else:
        selected_colors = tuple(dict.fromkeys(colors))
        unknown_colors = set(selected_colors) - BUOY_COLOR_SPECS.keys()
        if unknown_colors:
            raise ValueError(f"unknown buoy colors: {', '.join(sorted(unknown_colors))}")
    if not selected_colors:
        raise ValueError("at least one buoy color must be selected")

    masks = _matched_color_masks(frame, selected_colors, color_tolerance)
    opening_kernel = np.ones((3, 3), dtype=np.uint8)
    closing_kernel = np.ones((5, 5), dtype=np.uint8)
    detections = []

    for color in selected_colors:
        spec = BUOY_COLOR_SPECS[color]
        mask = cv2.morphologyEx(masks[color], cv2.MORPH_OPEN, opening_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, closing_kernel)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            if cv2.contourArea(contour) >= min_area:
                detections.append(
                    BuoyDetection(color, spec["role"], cv2.boundingRect(contour))
                )

    return sorted(detections, key=lambda detection: detection.box[:2])


def detect_red_buoys(frame, min_area=40, color_tolerance=12):
    """Return red course-boundary bounding boxes for backward compatibility."""
    return [
        detection.box
        for detection in detect_buoys(
            frame,
            min_area=min_area,
            colors=("red",),
            color_tolerance=color_tolerance,
        )
    ]
