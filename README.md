# Pantograph Wear Detection System

A Two-Stage Deep Learning architecture for detecting railway pantographs and classifying the severity of carbon strip wear.

This project uses:
1. **YOLOv8** (Stage 1) - To accurately localize and draw a bounding box around the pantograph structure in a full railway image.
2. **EfficientNet-B3** (Stage 2) - To classify the specific wear condition of the cropped pantograph as *Healthy*, *Moderate Wear*, or *Severe Wear*.

## Features
* **Two-Stage Inference Pipeline:** Filters out background noise by explicitly detecting the pantograph before assessing damage.
* **Video Inference:** Supports analyzing `.mp4` and `.avi` video feeds (samples frames at 1 FPS and aggregates health status).
* **Interactive UI Dashboard:** A beautiful, responsive frontend to upload images/videos and visualize the localized bounding boxes and severity classifications.

## 🚀 Setup & Installation (For Demo)

### Prerequisites
* Python 3.10+
* Git

### Step 1: Clone the Repository
```bash
git clone https://github.com/BhavanaMJ/pantograph-wear-detection.git
cd pantograph-wear-detection
```

### Step 2: Set up a Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Mac/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Backend API
The UI communicates with a local Python Flask backend that runs the PyTorch models.
```bash
# Make sure your virtual environment is activated
# Set the PYTHONPATH to the root directory
$env:PYTHONPATH="."  # (On Windows PowerShell)
export PYTHONPATH="." # (On Mac/Linux)

python src/api/app.py
```
*You should see `Starting Pantograph Backend API on port 5000...`*

### Step 5: Open the UI Dashboard
1. Navigate to the `dashboard/` folder in your file explorer.
2. Double click **`index.html`** to open it in your web browser (Chrome, Edge, Safari).
3. The UI is now fully operational!

---

## 📸 How to give the Demo

We have curated two specific folders containing perfect examples for the demo:

1. **`full_image_samples/`**: Use these images to demonstrate the **Two-Stage Pipeline**. These are wide-angle shots of trains. When uploaded, the system will draw a bounding box around the pantograph on the roof, and attach a severity label to the box.
2. **`sample_images/`**: Use these images to demonstrate pure classification accuracy. These are 12 pre-cropped images covering all 4 conditions with 96%+ confidence.

*For talking points and script, please refer to the `demo_guide.md` file!*
