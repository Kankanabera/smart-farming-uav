# 🌿 KrishiNoor — AI-Powered Plant Disease Detection & Advisory System

> An intelligent agricultural decision support system integrating a **Multi-Task MobileNetV2 architecture**, **Mahalanobis Out-of-Distribution (OOD) distance detection**, and **Google Gemini 2.5 Flash** for automated agronomic treatment advisories. Served via a FastAPI backend and consumed by a native Android client.

---

## 📋 Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Project Directory Structure](#project-directory-structure)
- [ML Pipeline](#ml-pipeline)
  - [Source-Level Deterministic Splitting](#source-level-deterministic-splitting)
  - [Multi-Task Architecture](#multi-task-architecture)
  - [Out-of-Distribution (OOD) Detection](#out-of-distribution-ood-detection)
  - [Temperature Calibration](#temperature-calibration)
- [FastAPI Backend](#fastapi-backend)
- [Android Application](#android-application)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Environment Setup](#environment-setup)
  - [Dataset Preparation & Training](#dataset-preparation--training)
  - [Running the API Server](#running-the-api-server)
- [API Reference](#api-reference)
- [Tech Stack](#tech-stack)

---

## Overview

**KrishiNoor** is an AI-powered diagnostic and advisory platform for precision agriculture. The core pipeline features:

1. **Multi-Task Deep Learning Backbone**: A shared **MobileNetV2** model featuring a dual-head architecture:
   - **Binary Head**: Outputs plant health probability ($P(\text{Healthy})$ vs $P(\text{Diseased})$).
   - **Multiclass Head**: 33-class plant pathology logits with temperature scaling ($T = 1.5$).
2. **Mahalanobis Feature-Space OOD Filtering**: Measures Euclidean / Normalized Mahalanobis distance from bottleneck features against known training centroids, actively rejecting non-leaf images, background noise, or unknown crop classes.
3. **Generative Agronomic Advisory**: Automatically triggers **Gemini 2.5 Flash** to provide a structured, actionable 4-part treatment plan (`immediate_action`, `organic_remedy`, `chemical_control`, and `prevention`) when diseases are identified.

---

## System Architecture

```
┌────────────────────────────────────────────────────────┐
│               Android Client (KrishiNoor)              │
│       Leaf Photo Capture + Optional GPS Metadata       │
└───────────────────────────┬────────────────────────────┘
                            │ POST /predict (multipart/form-data)
                            ▼
┌────────────────────────────────────────────────────────┐
│                FastAPI Server (main.py)                │
│                                                        │
│  ┌──────────────────────────────────────────────────┐  │
│  │ MobileNetV2 Bottleneck Feature Extractor         │  │
│  └────────────────────────┬─────────────────────────┘  │
│                           │ Bottleneck Embeddings       │
│                           ▼                            │
│  ┌──────────────────────────────────────────────────┐  │
│  │ Mahalanobis OOD Check (multitask_mahalanobis.npz)│  │
│  └────────────┬─────────────────────────┬───────────┘  │
│               │ Distance > Threshold    │ In-Distribution
│               ▼                         ▼              │
│     ┌───────────────────┐     ┌──────────────────────┐ │
│     │ Return OOD Status │     │ Dual-Head Inference  │ │
│     │ (Send to Expert)  │     │ - Binary Head        │ │
│     └───────────────────┘     │ - Multiclass Head    │ │
│                               └──────────┬───────────┘ │
│                                          │             │
│                                          ▼             │
│                               ┌──────────────────────┐ │
│                               │ Agreement & Decision │ │
│                               │ Engine               │ │
│                               └──────────┬───────────┘ │
│                                          │ If Diseased │
│                                          ▼             │
│                               ┌──────────────────────┐ │
│                               │ Gemini 2.5 Flash     │ │
│                               │ Structured Advisory  │ │
│                               └──────────┬───────────┘ │
│                                          │             │
│                                          ▼             │
│                                    JSON Payload        │
└────────────────────────────────────────────────────────┘
```

---

## Project Directory Structure

```
minor project/
├── .env                              # Environment variables (GEMINI_API_KEY)
├── source_split.py                   # Deterministic SHA-256 hash-based train/val/test splitting
├── data_generators.py                # Reusable ImageDataGenerator pipelines
├── multitask_model.py                # Multi-task MobileNetV2 training & OOD calibration pipeline
├── binary_model.py                   # Standalone binary classifier training pipeline
├── model.py                          # Multi-class baseline training and evaluation pipeline
├── create_multiclass_split.py        # Generates deterministic multi-class splits
├── create_binary_dataset.py          # Generates binary dataset from multi-class source
├── test_shared_split.py              # Unit tests for deterministic manifest verification
├── test_binary_model.py              # Visual verification test for binary classification
├── test_api.py                       # Automated test client for POST /predict
├── main.py                           # Production FastAPI server with GenAI advisory integration
│
├── best_multitask_model.h5           # Production Multi-Task model (binary + multiclass heads)
├── binary_model.h5                   # Standalone binary model checkpoint
├── multitask_metadata.json           # Class mapping, indices, and temperature calibration stats
├── multitask_mahalanobis.npz         # Centroids, precision matrices, and OOD distance threshold
│
├── original dataset/                 # Source dataset folders (33 classes)
├── dataset/                          # Generated deterministic train/val/test multi-class dataset
├── dataset_binary/                   # Generated deterministic train/val/test binary dataset
├── krishinoor-master/                # Native Android application source code
└── run_multitask_<timestamp>/        # Timestamped training artifacts, metrics, and plots
```

---

## ML Pipeline

### Source-Level Deterministic Splitting
* Uses `source_split.py` to create a hash-based manifest (`split_manifest.json`).
* Guarantees zero data leakage across binary and multi-task datasets by assigning identical images to corresponding `train` (80%), `val` (10%), and `test` (10%) splits.

### Multi-Task Architecture
* **Backbone**: MobileNetV2 pre-trained on ImageNet.
* **Bottleneck**: `GlobalAveragePooling2D` named `bottleneck_gap` $\rightarrow$ `BatchNormalization` $\rightarrow$ `Dense(256, relu)` $\rightarrow$ `Dropout(0.5)`.
* **Heads**:
  - `binary_head`: `Dense(1, activation='sigmoid')`
  - `multiclass_head`: `Dense(num_classes, activation=None)` (raw logits)
* **Training**: Two-phase transfer learning (Phase 1: frozen backbone with $\text{LR}=10^{-3}$; Phase 2: top 12 layers fine-tuned with $\text{LR}=10^{-5}$).

### Out-of-Distribution (OOD) Detection
* Computes feature vectors at the `bottleneck_gap` layer for all training samples.
* Calculates class centroids $\boldsymbol{\mu}_c$ and inverse diagonal covariance matrix $\boldsymbol{\Sigma}^{-1}$.
* Sets the OOD rejection threshold at the 99th percentile of in-distribution training distances.

### Temperature Calibration
* Post-processes multiclass logits using temperature scaling $\operatorname{softmax}(\mathbf{z} / T)$ with $T=1.5$ to prevent overconfident predictions on edge cases.

---

## FastAPI Backend

**Script:** `main.py`

The server provides unified single-pass inference and generative treatment planning.

### Decision Engine Matrix

| Scenario | Model Agreement | Condition / Confidence | Status Output | Decision |
|---|---|---|---|---|
| **OOD Triggered** | False | Distance > Threshold | `Unknown / out-of-distribution` | `Send to Expert` |
| **Healthy Concordance** | True | Binary $\ge 0.5$ & MC is Healthy | `Healthy` | `No Action Required` |
| **Diseased Concordance**| True | Binary $< 0.5$ & $\text{Conf} > 0.85$ | `Diseased` | `Alert Farmer` |
| **Diseased (Moderate)** | True | Binary $< 0.5$ & $0.60 \le \text{Conf} \le 0.85$ | `Diseased` | `Monitor` |
| **Low Confidence** | — | $\text{Conf} < 0.60$ | `Uncertain` | `Send to Expert` |

---

## Android Application

**Location:** `krishinoor-master/`  
**Language:** Kotlin  
**Role:**
- Captures crop leaves via camera or gallery.
- Extracts device GPS coordinates (`latitude`, `longitude`).
- Sends `multipart/form-data` requests to `/predict`.
- Renders color-coded status badges, confidence gauges, and structured 4-part treatment cards.

---

## Getting Started

### Prerequisites
- Python 3.10+
- Android Studio Ladybug or newer
- CUDA-compatible GPU (recommended for training)

### Environment Setup

1. **Clone repository and setup virtual environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   # source .venv/bin/activate   # Linux/macOS
   ```

2. **Install dependencies**:
   ```bash
   pip install tensorflow keras scikit-learn pandas matplotlib opencv-python \
               Pillow imagehash fastapi uvicorn python-multipart google-genai python-dotenv
   ```

3. **Configure API Keys**:
   Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

### Dataset Preparation & Training

1. **Generate Deterministic Dataset Splits**:
   ```bash
   python create_multiclass_split.py
   python create_binary_dataset.py
   ```

2. **Train Multi-Task Model & Compute OOD Statistics**:
   ```bash
   python multitask_model.py
   ```

3. **Train Standalone Binary Classifier**:
   ```bash
   python binary_model.py
   ```

### Running the API Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

* API Base: `http://127.0.0.1:8000`
* Swagger Documentation: `http://127.0.0.1:8000/docs`

---

## API Reference

### `POST /predict`

Executes multi-task inference, OOD validation, and advisory synthesis.

**Request (`multipart/form-data`):**
* `file` (*UploadFile, required*): Binary leaf image.
* `latitude` (*float, optional*): GPS latitude.
* `longitude` (*float, optional*): GPS longitude.

**Response (JSON):**
```json
{
  "plant": "Rose",
  "status": "Diseased",
  "disease": "Black Spot",
  "confidence": 0.96,
  "decision": "Alert Farmer",
  "model_agreement": true,
  "treatment_source": "gemini",
  "latitude": 20.2961,
  "longitude": 85.8245,
  "treatment": {
    "immediate_action": "Isolate the affected plant and prune infected leaves using sanitized shears.",
    "organic_remedy": "Apply neem oil spray or copper-based fungicide thoroughly to all foliage surfaces.",
    "chemical_control": "Apply an approved broad-spectrum protective fungicide according to local extension guidelines.",
    "prevention": "Maintain proper plant spacing for airflow, practice crop rotation, and avoid overhead watering."
  }
}
```

---

## Tech Stack

| Domain | Technology |
|---|---|
| **Deep Learning** | TensorFlow 2.x, Keras (MobileNetV2) |
| **Generative AI** | Google GenAI SDK (`gemini-2.5-flash`) |
| **Backend Web Framework**| FastAPI, Uvicorn, Pydantic |
| **Data Processing & CV** | OpenCV, PIL, NumPy, imagehash, scikit-learn |
| **Mobile Client** | Kotlin, Android SDK, Jetpack components |
