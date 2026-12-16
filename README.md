# Pantograph Wear Detection System

A two-stage computer vision pipeline for detecting railway pantographs and classifying carbon strip wear severity using **YOLOv8** (localization) and **EfficientNet-B3** (wear classification), served through a **Flask** API and an interactive web dashboard.

---

## Problem Statement

Manual inspection of railway pantograph carbon strips is slow and error-prone, while single-stage image classifiers struggle with cluttered railway backgrounds. Separating **object localization** from **fine-grained wear classification** isolates the pantograph region before evaluating strip condition.

---

## System Architecture

```mermaid
flowchart LR
    Input["Image / Video Input (.mp4, .avi)"] --> Stage1["Stage 1: YOLOv8 Detector (src/detection/)"]
    Stage1 --> Crop["Bounding Box Crop"]
    Crop --> Stage2["Stage 2: EfficientNet-B3 Classifier (src/classification/)"]
    Stage2 --> Out["Severity Output: Healthy / Moderate Wear / Severe Wear"]
    Out --> API["Flask API: /predict & /predict_video"]
    API --> UI["Interactive Dashboard (dashboard/)"]
```

---

## Verified Key Features

- **Two-Stage Inference Pipeline (`src/api/inference.py`):** Detects the pantograph bounding box first, then classifies wear severity on the cropped region.
- **Video Inference (`src/api/video_inference.py`):** Processes `.mp4` and `.avi` video feeds by sampling frames (1 FPS) and aggregating wear status.
- **Data & Preprocessing Toolkit (`src/preprocessing/`):** Modular scripts for frame extraction, resizing, deduplication, Sobel edge inspection, dataset splitting, and augmentation.
- **Model Training & Evaluation (`src/training/`, `src/evaluation/`):** Training pipelines for EfficientNet (`src/models/efficientnet.py`), MobileNet (`src/models/mobilenet.py`), and YOLOv8 (`src/detection/train.py`, `evaluate.py`).
- **Interactive Dashboard (`dashboard/`):** Frontend UI for uploading images/videos and visualizing localized bounding boxes and predictions.

---

## Technology Stack

- **Deep Learning & Vision:** PyTorch, Ultralytics YOLOv8, EfficientNet-B3, OpenCV, Albumentations
- **Backend & Serving:** Python 3.10+, Flask
- **Frontend Dashboard:** HTML, CSS, Vanilla JavaScript
- **Testing:** `tests/test_utils.py`, `test_api.py`, `test_infer.py`, `test_yolo.py`

---

## Project Structure

```text
pantograph-wear-detection/
├── src/
│   ├── api/              # Flask app (app.py), image & video inference
│   ├── classification/   # Stage 2 wear classifier
│   ├── detection/        # Stage 1 YOLOv8 training, evaluation, prediction
│   ├── evaluation/       # Evaluation metrics utilities
│   ├── models/           # EfficientNet and MobileNet definitions
│   ├── preprocessing/    # Frame extraction, augmentation, dataset checks
│   ├── training/         # Classifier training scripts
│   └── utils/            # Config, logging, device, seed, file management
├── dashboard/            # Web UI and sample images
├── configs/              # Pipeline configuration files
├── tests/                # Unit and inference tests
├── demo_guide.md         # Walkthrough and sample usage notes
├── main.py               # Entrypoint
└── requirements.txt      # Python dependencies
```

---

## Setup & Installation

```bash
git clone https://github.com/BhavanaMJ/pantograph-wear-detection.git
cd pantograph-wear-detection

python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Run Backend & Dashboard
```bash
python main.py
```
For local demo walkthroughs and sample image usage (`sample_images/`, `full_image_samples/`), see [demo_guide.md](demo_guide.md).

---

## API Endpoints (`src/api/app.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/predict` | Runs two-stage pantograph detection and wear classification on an uploaded image. |
| `POST` | `/predict_video` | Samples uploaded video frames and returns aggregated wear predictions. |

---

## Known Limitations

- Requires local model weights to be present in the configured paths for inference.
- Video inference processes sampled frames sequentially and is intended for offline/local analysis rather than high-throughput streaming.
- Model evaluation metrics depend on the local dataset split and are not hardcoded in this documentation.

