# Red Buoy Detection

OpenCV-based red-region detection for testing from images, videos, a USB
webcam, or a Raspberry Pi camera. The current detector marks red buoy
candidates with bounding boxes; it does not detect ships or control obstacle
avoidance.

## Run on a PC

Use Python 3.10–3.13 and install the project dependencies:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Pass an image or video file to test it:

```powershell
python ship_detect.py path\to\test_video.mp4
python ship_detect.py path\to\test_image.jpg --min-buoy-area 40
```

For a webcam, pass its index, usually `0`:

```powershell
python ship_detect.py 0
```

Press `q` to close the live preview. Increase `--min-buoy-area` to ignore
smaller red regions; its default is 40 pixels.

## Run on a Raspberry Pi

Use 64-bit Raspberry Pi OS Bookworm or newer. For a live preview window, use
the Desktop edition. Install the system camera support, then create a virtual
environment that can access Raspberry Pi's system-installed Picamera2 package:

```bash
sudo apt update
sudo apt install -y git python3-full python3-venv python3-picamera2
git clone https://github.com/8bitToad/shipdetect.git
cd shipdetect
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that the camera works:

```bash
rpicam-hello -t 5000
```

Start detection from the Pi desktop:

```bash
python ship_detect.py --min-buoy-area 40
```

The default source uses Picamera2 when available and otherwise falls back to
USB webcam 0. Select a USB webcam explicitly with `python ship_detect.py 0`.

## Detection limits

The detector thresholds red in HSV color space and filters small regions. It
is a color heuristic, not a trained buoy classifier: red boat parts, markers,
or reflections can be false positives, and dim or partially obscured buoys can
be missed. Validate and tune it with footage from the competition camera.
Detection only identifies candidate regions; it does not steer or avoid
obstacles.

The repository still contains legacy ship-training files and weights, but the
current detection program does not load or use them.
