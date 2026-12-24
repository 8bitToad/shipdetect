# Ship Detection

YOLOv8-based ship detection for laptop testing and Raspberry Pi camera inference. Training is intended for a PC with an NVIDIA GPU; the Raspberry Pi only runs the trained model.

## Included

- `ship_detect.py` — image/video/webcam/Pi camera detection with bounding boxes.
- `red_buoy_detection.py` — HSV color-based red-region detection used by the live pipeline.
- `train_ship_model.py` — fine-tunes YOLOv8n and merges ship categories into one `ship` class.
- `yolov8n.pt` — starting weights for fine-tuning.
- `ship_model.pt` — trained ship detector, ready for testing and Raspberry Pi inference.
- `requirements.txt` — Python package dependencies.

The dataset, virtual environment, and generated training runs are intentionally not in Git. The dataset is large and must be obtained separately; see [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md).

## Use the included model (skip training)

The trained `ship_model.pt` is already included in this repository. You do not
need the training dataset, an NVIDIA GPU, or to run `train_ship_model.py` just
to detect ships.

1. Clone the repository:

   ```bash
   git clone https://github.com/8bitToad/shipdetect.git
   cd shipdetect
   ```

2. To run it on a Raspberry Pi camera, follow the complete
   [Raspberry Pi walkthrough](#deploy-on-the-raspberry-pi) below. It installs
   the dependencies and runs detection with the included model.
3. To test it on a PC, use Python 3.10–3.13 and install the dependencies in a
   virtual environment. In PowerShell from the project folder:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python ship_detect.py path\to\ship_video.mp4 --model ship_model.pt --imgsz 640 --conf 0.15
   ```

   For a webcam, use `0` instead of the video path. No training or CUDA setup
   is needed for this inference test.

## Optional: retrain on an NVIDIA PC

Only follow this section if you want to train a new model. The commands below
match the RTX 3060 training PC used for this project. To run the already-trained
`ship_model.pt` on a Raspberry Pi, skip this section and the dataset download;
follow [Deploy on the Raspberry Pi](#deploy-on-the-raspberry-pi) instead.

Use Python 3.10–3.13 and a recent NVIDIA driver. In PowerShell from the cloned project folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use the venv interpreter directly as `.venv\Scripts\python.exe` for the commands below.

Check that PyTorch can see the RTX 3060:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

If CUDA is unavailable, install the CUDA-enabled PyTorch build using the official selector at https://pytorch.org/get-started/locally/, then rerun the check. Do not start a long training run until it reports your NVIDIA GPU.

## Get the training dataset

Download the **YOLOv8** export of SeaShips v1 from:

https://universe.roboflow.com/ship-detection-cedpa/seaships-spcag/dataset/1

Unzip it under `datasets/seaships/` so this file exists:

`datasets/seaships/data.yaml`

The dataset is from coastal surveillance cameras looking across the water, which is closer to our use than top-down/aerial imagery. It is still not footage from a moving boat; test and later supplement it with properly labeled images from the boat camera. Review [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md) for attribution and license details.

## Train

From the project directory, with the virtual environment active:

```powershell
python train_ship_model.py --data datasets/seaships/data.yaml --epochs 50 --imgsz 640 --device 0
```

The script combines the six SeaShips labels into one class. The best weights are written to:

`runs/detect/ship/weights/best.pt`

## Test on the training PC

```powershell
python ship_detect.py path\to\ship_video.mp4 --model ship_model.pt --imgsz 960 --conf 0.15
```

For a still image, pass the image path. For a webcam, pass its index, usually `0`. Press `q` to close the display.

## Deploy on the Raspberry Pi

Use **64-bit Raspberry Pi OS Bookworm or newer**. For the live preview window, use the Desktop edition. The trained `ship_model.pt` is included in this repository (about 6 MB); the training dataset and training-PC GPU setup are not needed on the Pi.

Install the system camera support and create a virtual environment that can see Raspberry Pi's system-installed Picamera2 package:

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

For a Raspberry Pi camera, confirm it is connected and working:

```bash
rpicam-hello -t 5000
```

Then start detection from the Pi desktop:

```bash
python ship_detect.py --model ship_model.pt --imgsz 320 --conf 0.15
```

The default camera source uses Picamera2 when available; otherwise it falls back to USB webcam 0. To select a USB webcam explicitly, run `python ship_detect.py 0 --model ship_model.pt --imgsz 320 --conf 0.15`. Press `q` to quit. A Pi 4 can be slow; use `--imgsz 320` for a faster starting point, or try 416 for more detail at the cost of speed. Accuracy on cruise ships and small boats may be lower than on cargo ships, so test with the actual camera and vessels before relying on it.

The detector also marks sufficiently large red regions as `Red buoy`; tune the
pixel-area cutoff with `--min-buoy-area` (default: 40). This is a color
heuristic, not a trained buoy classifier: red boat parts, markers, and
reflections can be false positives, while dim or partially obscured buoys can
be missed. Validate and tune it with footage from the competition camera. It
only identifies candidate regions and does not steer or avoid obstacles.
