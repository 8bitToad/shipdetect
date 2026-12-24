# Competition Buoy Detection

OpenCV color detection for the competition's five specified buoy colors. The
default runtime uses broad HSV ranges so that white balance, exposure, and
water conditions can shift an observed buoy color without losing detection. It
supports images, videos, USB webcams, and the Raspberry Pi camera; it does not
detect ships or control obstacle avoidance.

## Competition colors

The detector uses HSV ranges tuned around the RAL colors in the course PDF:

- Red `RAL 3020`: course boundary buoys
- Yellow `RAL 1026`: obstacle buoys
- Orange `RAL 2004`: target buoy
- Green `RAL 6037`: target buoy
- Black `RAL 9005`: target buoy

## AI-assisted buoy detection

The color/shape mode is useful for controlled tests, but an AI model trained on
real buoy footage is recommended for reliable operation. Build a YOLO dataset
with `images/train`, `labels/train`, `images/val`, and `labels/val` directories.
Use one tight box around every visible buoy and this exact `data.yaml` class
order:

```yaml
names:
  0: red
  1: yellow
  2: orange
  3: green
  4: black
train: images/train
val: images/val
```

The PDF distinguishes the following forms and exact nominal colors. Red boundary
and yellow obstacle buoys are pear-shaped, 300 mm in diameter and 500 mm high
excluding the flag. Their colors are RAL 3020 (RGB 204, 6, 5) and RAL 1026 (RGB
255, 255, 0). The three target buoys are 640 mm in diameter and 950 mm high in
RAL 9005 (RGB 10, 10, 10), RAL 2004 (RGB 244, 70, 17), and RAL 6037 (RGB 0,
143, 57). Figure 2 represents these larger target buoys with a rounded
cylindrical body and lifting eye. The PDF warns that size and color can vary and
that the buoys are partially submerged, so the generator varies exposure and
visible height while retaining these nominal dimensions and silhouettes.

Collect camera-representative samples with different distances, perspectives,
weather, exposure, waves, reflections, and partial occlusion. Include empty
water and negative examples containing similarly colored objects that are not
buoys. Start with at least 100–200 labeled images per class and expand using
footage from failed runs; 500+ varied images per class is a safer target.

Train the model from this folder:

```bash
python train_buoy_model.py --data path/to/data.yaml --epochs 100 --device 0
```

Use CPU if no NVIDIA GPU is available (`--device cpu`). Then run inference with
the generated `runs/buoy/train/weights/best.pt` file:

```bash
python buoy_detect.py 0 --model runs/buoy/train/weights/best.pt --conf 0.35
```

Record the processed camera feed required for post-run delivery with `--record`:

```bash
python buoy_detect.py 0 --model buoy_model.pt --record recordings/buoy_run.mp4
```

The MP4 contains every processed frame, detection boxes and class labels, plus
a UTC timestamp in each frame. The recording rate follows the source frame rate
and falls back to 30 FPS when the source does not report one (above the
specification's minimum of 1 Hz).

The model must contain exactly the five buoy color classes. AI mode uses the
learned appearance and shape directly, while omitting `--model` retains the
strict color/shape heuristic.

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
python buoy_detect.py path\to\test_video.mp4
python buoy_detect.py path\to\test_image.jpg --min-buoy-area 40
```

For a webcam, pass its index, usually `0`:

```powershell
python buoy_detect.py 0
```

Press `q` to close the live preview. Increase `--min-buoy-area` to ignore
smaller color regions; its default is 40 pixels. To avoid unrelated classes
while testing, select only the relevant colors with `--colors`, for example:

```powershell
python buoy_detect.py 0 --colors red yellow
```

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
python buoy_detect.py --min-buoy-area 40
```

The default source uses Picamera2 when available and otherwise falls back to
USB webcam 0. Select a USB webcam explicitly with `python buoy_detect.py 0`.

## Detection limits

The default detector is a camera-tolerant color heuristic, not a trained buoy
classifier. It can report similarly colored objects. Restrict `--colors` during
setup and adjust `--min-buoy-area` to reduce noise at the expected distance.
The synthetic bootstrap AI model is experimental and should not be used for
competition testing until it has been fine-tuned on real, labeled footage.
