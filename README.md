# Ship Detection

YOLOv8-based ship detection for laptop testing and Raspberry Pi camera inference. Training is intended for a PC with an NVIDIA GPU; the Raspberry Pi only runs the trained model.

## Included

- `ship_detect.py` — image/video/webcam/Pi camera detection with bounding boxes.
- `train_ship_model.py` — fine-tunes YOLOv8n and merges ship categories into one `ship` class.
- `yolov8n.pt` — starting weights for fine-tuning.
- `ship_model.pt` — trained ship detector, ready for testing and Raspberry Pi inference.
- `requirements.txt` — Python package dependencies.

The dataset, virtual environment, and generated training runs are intentionally not in Git. The dataset is large and must be obtained separately; see [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md).

## Setup on the training PC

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

If CUDA is unavailable, install the CUDA-enabled PyTorch build using the official selector at https://pytorch.org/get-started/locally/, then rerun the check. Do not start a long training run until it reports the RTX 3060.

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

Clone this repository on the Pi; it already includes the trained weights, so you do not need to copy the dataset or training run. Install the Pi camera/OpenCV system packages appropriate for its Raspberry Pi OS, and install Ultralytics in a compatible Python environment. From the project directory on the Pi, run:

```bash
python3 ship_detect.py --model ship_model.pt --imgsz 320 --conf 0.15
```

The script uses Picamera2 when available; otherwise it falls back to webcam 0. A Pi 4 can be slow; lower `--imgsz` to 320 or 416 if necessary. Verify detection speed and accuracy on recorded footage before relying on live operation.
