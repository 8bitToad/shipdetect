"""Generate a bootstrap synthetic buoy dataset for initial training."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from buoy_detection import BUOY_COLOR_SPECS


CLASS_COLORS = list(BUOY_COLOR_SPECS)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic buoy training images.")
    parser.add_argument("--output", default="datasets/buoys")
    parser.add_argument("--train", type=int, default=500)
    parser.add_argument("--val", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def water_background(width, height, rng):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    sky_height = int(height * rng.uniform(0.35, 0.6))
    sky = rng.integers((115, 90, 35), (240, 210, 180), size=(1, 1, 3), dtype=np.int16)[0, 0]
    water = rng.integers((90, 45, 10), (190, 140, 80), size=(1, 1, 3), dtype=np.int16)[0, 0]
    image[:sky_height] = sky
    image[sky_height:] = water
    for y in range(max(0, sky_height - 2), height):
        brightness = rng.normal(0, 12)
        row = image[y].astype(np.int16) + int(brightness)
        image[y] = np.clip(row, 0, 255)
    noise = rng.normal(0, 4, image.shape).astype(np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(image, (3, 3), 0)


def draw_buoy(image, center, width, spec, rng):
    """Draw the PDF-specified pear or cylindrical buoy silhouette."""
    cx, cy = center
    width = max(8, int(width))
    height = max(12, int(width * spec["height_mm"] / spec["diameter_mm"]))
    color = np.array(tuple(reversed(spec["rgb"])), dtype=np.float32)
    shade = tuple(int(value) for value in np.clip(color * rng.uniform(0.72, 1.08), 0, 255))
    visible_fraction = rng.uniform(0.58, 1.0)
    visible_bottom = cy + int(height * (visible_fraction - 0.5))

    if spec["shape"] == "pear":
        profile = np.array([
            (cx, cy - height // 2),
            (cx + int(width * 0.20), cy - int(height * 0.42)),
            (cx + int(width * 0.38), cy - int(height * 0.18)),
            (cx + width // 2, cy + int(height * 0.16)),
            (cx + int(width * 0.30), cy + int(height * 0.39)),
            (cx, cy + height // 2),
            (cx - int(width * 0.30), cy + int(height * 0.39)),
            (cx - width // 2, cy + int(height * 0.16)),
            (cx - int(width * 0.38), cy - int(height * 0.18)),
            (cx - int(width * 0.20), cy - int(height * 0.42)),
        ], dtype=np.int32)
    else:
        half_width = width // 2
        cap = max(2, int(width * 0.20))
        profile = np.array([
            (cx - half_width + cap, cy - height // 2),
            (cx + half_width - cap, cy - height // 2),
            (cx + half_width, cy - height // 2 + cap),
            (cx + half_width, cy + height // 2 - cap),
            (cx + half_width - cap, cy + height // 2),
            (cx - half_width + cap, cy + height // 2),
            (cx - half_width, cy + height // 2 - cap),
            (cx - half_width, cy - height // 2 + cap),
        ], dtype=np.int32)

    body_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(body_mask, [profile], 255)
    body_mask[visible_bottom + 1:] = 0
    image[body_mask != 0] = shade
    visible_y = np.flatnonzero(np.any(body_mask != 0, axis=1))
    visible_x = np.flatnonzero(np.any(body_mask != 0, axis=0))

    top = cy - height // 2
    if spec["has_flag"]:
        pole_top = top - max(10, int(height * 0.42))
        cv2.line(image, (cx, top), (cx, pole_top), (120, 120, 120), max(1, width // 12))
        flag = np.array([
            (cx, pole_top),
            (cx + max(8, int(width * 0.65)), pole_top + max(3, int(height * 0.08))),
            (cx, pole_top + max(7, int(height * 0.18))),
        ], dtype=np.int32)
        cv2.fillPoly(image, [flag], shade)
    else:
        eye_radius = max(2, int(width * 0.08))
        cv2.ellipse(
            image,
            (cx, top - eye_radius),
            (eye_radius, eye_radius),
            0,
            0,
            360,
            (55, 55, 55),
            max(1, width // 18),
        )

    return visible_x[0], visible_y[0], visible_x[-1], visible_y[-1]


def generate_image(width, height, rng):
    image = water_background(width, height, rng)
    labels = []
    count = rng.integers(1, 4)
    occupied = []
    for _ in range(count):
        class_id = int(rng.integers(0, len(CLASS_COLORS)))
        name = CLASS_COLORS[class_id]
        spec = BUOY_COLOR_SPECS[name]
        pixels_per_mm = rng.uniform(0.025, 0.085)
        buoy_width = spec["diameter_mm"] * pixels_per_mm
        for _attempt in range(20):
            margin = max(25, int(buoy_width))
            cx = int(rng.integers(margin, width - margin))
            cy = int(rng.integers(int(height * 0.48), height - max(25, int(buoy_width))))
            if all(abs(cx - old_x) > 55 for old_x, _ in occupied):
                break
        x1, y1, x2, y2 = draw_buoy(image, (cx, cy), buoy_width, spec, rng)
        occupied.append((cx, cy))
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2)
        labels.append((class_id, (x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height))

    alpha = rng.uniform(0.75, 1.15)
    beta = rng.integers(-15, 16)
    return cv2.convertScaleAbs(image, alpha=alpha, beta=int(beta)), labels


def write_split(root, split, count, rng):
    images = root / "images" / split
    labels = root / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        image, annotations = generate_image(640, 360, rng)
        stem = f"synthetic_{split}_{index:05d}"
        cv2.imwrite(str(images / f"{stem}.jpg"), image)
        with (labels / f"{stem}.txt").open("w", encoding="utf-8") as label_file:
            label_file.writelines(
                f"{class_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}\n"
                for class_id, cx, cy, width, height in annotations
            )


def main():
    args = parse_args()
    if args.train < 1 or args.val < 1:
        raise SystemExit("train and validation counts must be positive")
    rng = np.random.default_rng(args.seed)
    root = Path(args.output)
    write_split(root, "train", args.train, rng)
    write_split(root, "val", args.val, rng)
    config = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {index: name for index, name in enumerate(CLASS_COLORS)},
    }
    with (root / "data.yaml").open("w", encoding="utf-8") as config_file:
        yaml.safe_dump(config, config_file, sort_keys=False)
    print(f"Generated {args.train + args.val} images: {root / 'data.yaml'}")


if __name__ == "__main__":
    main()
