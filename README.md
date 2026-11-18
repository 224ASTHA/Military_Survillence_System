# Aerial Object Detection and Classification

An AI-based aerial surveillance system that detects and classifies objects in **Infrared (IR) and Visible (V) video footage**. The system identifies four aerial object categories: **Airplane, Bird, Drone, and Helicopter**, using deep learning models optimized to run on CPU or GPU based on availability.

## Project Overview

This project implements an aerial object detection and classification pipeline using computer vision and deep learning. It processes video footage, extracts frames, uses bounding box annotations to prepare training data, and trains models to recognize aerial objects.

Two independent models are trained:

| Model | Architecture | Purpose |
|---|---|---|
| Object Classifier | MobileNetV3-Small | Classifies individual object crops |
| Object Detector | YOLOv8n | Detects and classifies objects directly in video frames |

The YOLOv8 detector is used for final video inference, while MobileNetV3-Small serves as an independent crop-classification model and baseline for evaluation.

## Key Features

- **Dual-Sensor Support:** Processes both Infrared (IR) and Visible (V) videos.
- **Multi-Class Detection:** Identifies airplanes, birds, drones, and helicopters.
- **Object Detection:** Locates aerial objects using bounding boxes.
- **Object Classification:** Predicts the category of detected aerial objects.
- **Custom Dataset Preparation:** Extracts video frames, generates object crops, and prepares YOLO-compatible datasets.
- **Independent Model Training:** Trains a MobileNetV3 classifier and YOLOv8 detector separately.
- **CPU-Based Execution:** Designed to work without GPU acceleration.
- **Video Inference:** Generates annotated videos displaying detected objects and their predicted classes.

## System Architecture

```text
       IR Videos + Visible Videos
                  |
           Label CSV Files
                  |
                  v
           prepare_data.py
                  |
        +---------+----------+
        |                    |
   Object Crops         YOLO Dataset
        |                    |
        v                    v
 train_classifier.py   train_detector.py
        |                    |
        v                    v
  classifier.pt        best.pt
        |                    |
        v                    v
  Classification       infer_video.py
  Evaluation                |
                             v
                    Annotated Video
```

## Dataset Description

The dataset contains two types of aerial video footage:

- **Video_IR:** Infrared video recordings.
- **Video_V:** Visible-spectrum video recordings.

Each video has a corresponding MATLAB label file (`*_LABELS.mat`) containing frame-wise bounding box annotations.

The object categories are extracted from video filenames.

**Supported Classes:**
- Airplane
- Bird
- Drone
- Helicopter

Since MATLAB `groundTruth` objects are not directly compatible with the Python data pipeline, the annotations are first exported into CSV files using MATLAB.

**CSV Annotation Format:**

| Column | Description |
|---|---|
| frame | Frame number (0-based) |
| x | Bounding box X-coordinate |
| y | Bounding box Y-coordinate |
| w | Bounding box width |
| h | Bounding box height |
| label | Object category |

## Project Structure

```text
Aerial-Object-Detection/
│
├── config.py
├── matlab_export_labels.m
├── prepare_data.py
├── train_classifier.py
├── train_detector.py
├── infer_video.py
├── requirements.txt
│
├── prepared/
│   ├── cls/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   │
│   └── yolo/
│       ├── images/
│       └── labels/
│
├── classifier.pt
│
└── runs/
    └── aerial/
        └── weights/
            └── best.pt
```

## Technologies Used

| Technology | Application |
|---|---|
| Python | Core programming language |
| OpenCV | Video processing and frame extraction |
| YOLOv8n | Object detection and classification |
| MobileNetV3-Small | Image classification |
| PyTorch | Deep learning model training |
| Ultralytics | YOLO model training and inference |
| MATLAB | Exporting ground-truth annotations |
| Pandas | CSV annotation processing |
| NumPy | Numerical operations |

## Installation and Setup

**1. Clone the Repository**

```bash
git clone <repository-url>
cd Aerial-Object-Detection
```

**2. Create a Virtual Environment**

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

**3. Install Dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure Dataset Paths**

Update the dataset paths in `config.py`:

```python
DATA_DIR = Path(r"D:\Drone-Detection-dataset\DATA_DIR")

LABELS_CSV_DIR = Path(
    r"D:\Drone-Detection-dataset\LABELS_CSV_DIR"
)
```

Make sure the folder paths match your local dataset structure.

## Execution Workflow

Follow these steps to train and run the complete system.

### Step 1: Export MATLAB Annotations

Run `matlab_export_labels.m` in MATLAB to convert the `.mat` ground-truth files into CSV annotations.

The exported CSV files should be placed inside the `labels_csv` directory.

*Note: MATLAB Computer Vision Toolbox is required for processing the groundTruth objects.*

### Step 2: Prepare the Dataset

```bash
python prepare_data.py
```

This script:
- Extracts frames from the input videos.
- Generates object crops with padding.
- Converts bounding boxes into YOLO annotation format.
- Splits the dataset into training, validation, and testing sets by video.

### Step 3: Train the Classification Model

```bash
python train_classifier.py
```

Trains MobileNetV3-Small using the extracted object crops and saves the trained model as `classifier.pt`.

### Step 4: Train the Object Detection Model

```bash
python train_detector.py
```

Fine-tunes YOLOv8n using the prepared frames and bounding box annotations.

The best-performing weights are saved at:

```text
runs/aerial/weights/best.pt
```

**Note:** Training on CPU may take several hours depending on the dataset size and system specifications.

### Step 5: Run Video Inference

```bash
python infer_video.py "path\to\input_video.mp4" output.mp4
```

The trained YOLOv8 model processes the input video and generates an annotated output video containing:
- Detected objects.
- Bounding boxes.
- Predicted class labels.
- Detection confidence scores.

## Model Evaluation

The models are evaluated independently using the test dataset.

**Classifier Evaluation:**
- Accuracy
- Loss
- Confusion Matrix
- Class-wise classification performance

**Detector Evaluation:**
- Precision
- Recall
- mAP (Mean Average Precision)
- Confusion Matrix

The detector's confusion matrix can be found in the YOLO training results directory.
## Author

Developed as an AI-based aerial surveillance and object recognition project using computer vision and deep learning.
