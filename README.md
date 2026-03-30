# 🌿 KrishiNoor — AI-Powered Plant Disease Detection System

> A dual-stage deep learning pipeline for real-time plant disease classification, served via a FastAPI REST API and consumed by a native Android application.

---

## 📋 Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [ML Pipeline](#ml-pipeline)
  - [Dataset Preparation](#dataset-preparation)
  - [Binary Classifier (Stage 1)](#binary-classifier-stage-1)
  - [Multi-Class Classifier (Stage 2)](#multi-class-classifier-stage-2)
- [FastAPI Backend](#fastapi-backend)
- [Android Application](#android-application)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Training the Models](#training-the-models)
  - [Running the API Server](#running-the-api-server)
- [API Reference](#api-reference)
- [Supported Plant Classes](#supported-plant-classes)
- [Report Outputs](#report-outputs)
- [Tech Stack](#tech-stack)

---

## Overview

**KrishiNoor** is a minor project that leverages transfer learning with **MobileNetV2** to detect plant diseases from leaf images. The system uses a **two-stage inference pipeline**:

1. **Stage 1 — Binary Classifier**: Determines whether a plant is *Healthy* or *Diseased*.
2. **Stage 2 — Multi-Class Classifier**: Identifies the specific plant species and disease type across **33 classes** spanning 9 plant species.

A **FastAPI** server exposes a `/predict` endpoint that accepts an image upload (along with optional GPS coordinates) and returns a structured JSON response. A companion **Android app** (KrishiNoor) captures images, calls the API, and displays results with scan history.

---

## System Architecture

```
┌─────────────────────────────┐
│      Android App (Kotlin)   │
│   Camera → REST API Call    │
└────────────┬────────────────┘
             │  POST /predict (multipart: image, lat, lon)
             ▼
┌─────────────────────────────┐
│   FastAPI Backend (Python)  │
│                             │
│  ┌──────────────────────┐   │
│  │ Stage 1: binary_model│   │  Healthy vs Diseased
│  │   (MobileNetV2)      │   │  → Score ≥ 0.5 = Healthy
│  └──────────┬───────────┘   │
│             │               │
│  ┌──────────▼───────────┐   │
│  │ Stage 2: best_model  │   │  33-class disease ID
│  │   (MobileNetV2)      │   │  → Plant species + disease
│  └──────────┬───────────┘   │
│             │               │
│       JSON Response         │
└─────────────────────────────┘
```

**Response fields:** `plant`, `status`, `disease`, `confidence`, `decision`, `latitude`, `longitude`

---

## Project Structure

```
minor project/
├── main.py                    # FastAPI server — dual-stage inference endpoint
├── model.py                   # Multi-class model training pipeline (MobileNetV2)
├── binary_model.py            # Binary model training pipeline (Healthy vs Diseased)
├── data_generators.py         # Reusable ImageDataGenerator factory
├── create_binary_dataset.py   # Constructs binary dataset from multi-class source
├── verify_dataset.py          # Dataset sanity checks (structure, counts, balance)
├── reorganize_dataset.py      # Dataset reorganization utility
├── test_api.py                # API integration tests
├── test_binary_model.py       # Binary model unit tests
│
├── best_model.h5              # Trained multi-class model (production)
├── binary_model.h5            # Trained binary model (production)
├── model_baseline.h5          # Baseline model (pre fine-tuning)
│
├── dataset/                   # Raw multi-class dataset (33 class folders)
│   ├── train/
│   ├── val/
│   └── test/
├── dataset_binary/            # Binary dataset source (Healthy / Diseased)
├── dataset_binary_split/      # Split binary dataset (train / val / test)
│
├── krishinoor-master/         # Android application (Kotlin + Gradle)
│   └── src/main/
│
├── run_<timestamp>/           # Per-run training artefacts
│   ├── best_model.h5
│   ├── graphs/
│   └── report_outputs/
│       ├── graphs/            # Accuracy, loss, confusion matrix plots
│       ├── tables/            # CSVs: classification report, class accuracy, etc.
│       └── sample_outputs/    # Sample prediction images
│
└── graphs/                    # Global graph outputs
```

---

## ML Pipeline

### Dataset Preparation

**Step 1 — Raw Dataset Cleaning** (`model.py: clean_dataset`)
- Removes non-image files (non `.jpg`/`.jpeg`/`.png`)
- Discards corrupted images (unreadable by OpenCV)
- Filters out images smaller than 50×50 px
- Removes near-blank images (mean pixel value < 5 or > 250)

**Step 2 — Blur & Duplicate Removal** (`model.py: clean_blur_and_duplicates`)
- Uses Laplacian variance to detect blurry images (threshold: 100)
- Uses perceptual hashing (`imagehash.phash`) to detect and remove duplicates

**Step 3 — Dataset Splitting** (`model.py: split_dataset_if_needed`)
- Splits each class: **70% train / 15% val / 15% test**
- Incremental — only processes new images (tracked via `split_log.json`)
- Never re-splits existing images to preserve reproducibility

**Step 4 — Binary Dataset Creation** (`create_binary_dataset.py`)
- Reads from multi-class source, maps `*_healthy` folders → `Healthy/`, all others → `Diseased/`
- Renames files with class prefix to avoid conflicts

---

### Binary Classifier (Stage 1)

**Script:** `binary_model.py`

| Parameter | Value |
|---|---|
| Base Model | MobileNetV2 (ImageNet weights) |
| Input Size | 160 × 160 × 3 |
| Output | Sigmoid (binary) |
| Classes | Healthy / Diseased |
| Batch Size | 32 |
| Phase 1 LR | 0.001 (frozen base) |
| Phase 2 LR | 5e-6 (top 30 layers unfrozen) |
| Loss | Binary Crossentropy |
| Callbacks | EarlyStopping (patience=3), ModelCheckpoint |

**Augmentation:** rotation (20°), horizontal flip, zoom (20%)

**Inference logic:**
- Score ≥ 0.5 → Healthy; Score < 0.5 → Diseased
- Confidence < 0.6 → `"Send to Expert"` (uncertain)

---

### Multi-Class Classifier (Stage 2)

**Script:** `model.py`

| Parameter | Value |
|---|---|
| Base Model | MobileNetV2 (ImageNet weights) |
| Input Size | 160 × 160 × 3 |
| Output | Softmax (33 classes) |
| Batch Size | 16 |
| Phase 1 LR | 0.001 (frozen base, 5 epochs) |
| Phase 2 LR | 1e-5 (top 50 layers unfrozen, 5 epochs) |
| Loss | Categorical Crossentropy |
| Class Weights | `sklearn.utils.class_weight.compute_class_weight('balanced')` |
| Callbacks | EarlyStopping (patience=3), ModelCheckpoint |

**Augmentation:** rotation (25°), width/height shift (20%), zoom (20%), shear (15%), horizontal flip

**Decision thresholds (diseased):**
| Confidence | Decision |
|---|---|
| > 0.85 | Alert Farmer |
| 0.60 – 0.85 | Monitor |
| < 0.60 | Send to Expert |

---

## FastAPI Backend

**Script:** `main.py`

The server loads both models at startup and exposes a single prediction endpoint.

### Preprocessing
1. Decode uploaded image bytes → PIL Image → NumPy RGB array
2. Resize to 160×160 using OpenCV
3. Normalize to [0, 1]
4. Add batch dimension

### Dual-Stage Inference
1. Run `binary_model` → get Healthy/Diseased score + binary confidence
2. Always run `multiclass_model` → get plant species name + disease label
3. Merge results: binary status + multi-class species + confidence-based decision

---

## Android Application

**Location:** `krishinoor-master/`  
**Language:** Kotlin  
**Build:** Gradle (Kotlin DSL)

The Android app (`KrishiNoor`) connects to the FastAPI backend, uploads leaf images (from camera or gallery), and displays:
- Plant species name
- Health status (Healthy / Diseased)
- Disease name
- Confidence score
- Recommended action
- GPS coordinates of the scan
- Scan history (stored in SharedPreferences as JSON logs)

---

## Getting Started

> ⚠️ **Note:** Model files (`best_model.h5`, `binary_model.h5`) are not included
> in this repository due to size. Train them using the steps above or contact
> the author for the pretrained weights.

### Prerequisites

- Python 3.9+
- pip
- Android Studio (for the Android app)
- A GPU is recommended for training (CPU training is slow)

### Installation

```bash
# Clone or navigate to the project directory
cd "c:/Desktop/minor project"

# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# Install Python dependencies
pip install tensorflow keras scikit-learn pandas matplotlib opencv-python \
            Pillow imagehash fastapi uvicorn python-multipart
```

### Training the Models

**1. Verify your dataset structure:**
```bash
python verify_dataset.py
```

**2. Train the multi-class model** (runs cleaning, splitting, training, and report generation):
```bash
python model.py
```

**3. Create the binary dataset** (run once):
```bash
python create_binary_dataset.py
```

**4. Train the binary classifier:**
```bash
python binary_model.py
```

> Trained models are saved as `best_model.h5` and `binary_model.h5` in the project root.  
> Each run also creates a timestamped `run_<YYYYMMDD_HHMMSS>/` folder with full graphs and report tables.

### Running the API Server

```bash
# Ensure both .h5 model files are in the project root
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at: `http://localhost:8000`  
Interactive docs: `http://localhost:8000/docs`

> **Android App:** Update `API_URL` in `ScanActivity.kt` to point to the machine running the FastAPI server:
> ```kotlin
> private val API_URL = "http://YOUR_PC_IP:8000/predict"
> ```

---

## API Reference

### `POST /predict`

Accepts a multipart form upload.

**Request Parameters:**

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | image file | ✅ | Leaf image (JPG, PNG) |
| `latitude` | float | ❌ | GPS latitude (default: 0.0) |
| `longitude` | float | ❌ | GPS longitude (default: 0.0) |

**Response (JSON):**

```json
{
  "plant":      "Tomato",
  "status":     "Diseased",
  "disease":    "Late blight",
  "confidence": 0.91,
  "decision":   "Alert Farmer",
  "latitude":   28.6139,
  "longitude":  77.2090
}
```

**Possible `status` values:** `"Healthy"`, `"Diseased"`, `"Uncertain"`  
**Possible `decision` values:** `"No Action Required"`, `"Alert Farmer"`, `"Monitor"`, `"Send to Expert"`

---

## Supported Plant Classes

The multi-class model classifies **33 categories** across **9 plant species**:

| Plant | Diseases / Conditions |
|---|---|
| **Apple** | Apple scab, Black rot, Cedar apple rust, Healthy |
| **Cherry** | Powdery mildew, Healthy |
| **Corn** | Cercospora leaf spot / Gray leaf spot, Common rust, Northern Leaf Blight, Healthy |
| **Grape** | Black rot, Esca (Black Measles), Leaf blight (Isariopsis Leaf Spot), Healthy |
| **Peach** | Bacterial spot, Healthy |
| **Pepper (Bell)** | Bacterial spot, Healthy |
| **Potato** | Early blight, Late blight, Healthy |
| **Strawberry** | Leaf scorch, Healthy |
| **Tomato** | Bacterial spot, Early blight, Late blight, Leaf Mold, Septoria leaf spot, Spider mites, Target Spot, Yellow Leaf Curl Virus, Mosaic virus, Healthy |

---

## Report Outputs

Each training run generates a timestamped `run_<timestamp>/report_outputs/` folder containing:

### Graphs (`report_outputs/graphs/`)
| File | Description |
|---|---|
| `combined_accuracy.png` | Training + fine-tuning accuracy curves |
| `combined_loss.png` | Training + fine-tuning loss curves |
| `precision_recall_f1.png` | Bar chart of weighted P/R/F1 |
| `confusion_matrix_full.png` | Normalized confusion matrix (all 33 classes) |
| `confusion_matrix_top10.png` | Confusion matrix for top-10 classes |
| `dataset_distribution.png` | Training image count per class |

### Tables (`report_outputs/tables/`)
| File | Description |
|---|---|
| `training_accuracy_table.csv` | Epoch-wise train/val accuracy |
| `training_loss_table.csv` | Epoch-wise train/val loss |
| `classification_report.csv` | Per-class precision, recall, F1 |
| `class_wise_accuracy.csv` | Per-class accuracy sorted descending |
| `confusion_summary.csv` | Overall correct/incorrect prediction counts |
| `dataset_summary.csv` | Image count per class in training set |
| `dataset_split.csv` | Total images in train/val/test splits |
| `model_architecture.txt` | Full Keras model summary |
| `training_config.txt` | Hyperparameters and training configuration |

### Sample Predictions (`report_outputs/sample_outputs/`)
- `sample_prediction_1.png` through `sample_prediction_5.png` — random test images with true label, predicted label, and confidence.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | TensorFlow / Keras |
| Base Architecture | MobileNetV2 (ImageNet pretrained) |
| Data Processing | NumPy, OpenCV, Pillow, imagehash |
| Evaluation | scikit-learn (metrics, class weights) |
| Reporting | Matplotlib, pandas |
| REST API | FastAPI + Uvicorn |
| Mobile App | Kotlin (Android) |
| Build System | Gradle (Kotlin DSL) |

---

> **Project Type:** Minor Project — AI/ML + Mobile Integration  
> **Domain:** Precision Agriculture / Smart Farming
