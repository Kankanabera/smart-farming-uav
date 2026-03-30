from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import numpy as np
import cv2
import tensorflow as tf

app = FastAPI(title="Plant Disease Detection API — Dual Model")

# Enable CORS for mobile app connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────────────────────
# LOAD MODELS
# ──────────────────────────────────────────────────────────────

# Stage 1: Binary model — Healthy vs Diseased
BINARY_MODEL_PATH = 'binary_model.h5'
try:
    binary_model = tf.keras.models.load_model(BINARY_MODEL_PATH)
    print("✅ Binary model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading binary model: {e}")
    binary_model = None

# Stage 2: Multi-class model — detects specific disease type
MULTICLASS_MODEL_PATH = 'best_model.h5'
try:
    multiclass_model = tf.keras.models.load_model(MULTICLASS_MODEL_PATH)
    print("✅ Multi-class model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading multi-class model: {e}")
    multiclass_model = None

# ──────────────────────────────────────────────────────────────
# CLASS NAMES (sorted alphabetically — matches training order)
# ──────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Cherry___Powdery_mildew", "Cherry___healthy",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot", "Corn___Common_rust",
    "Corn___Northern_Leaf_Blight", "Corn___healthy", "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
    "Potato___Late_blight", "Potato___healthy", "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"
]


# ──────────────────────────────────────────────────────────────
# LABEL PARSER UTILITY
# ──────────────────────────────────────────────────────────────
def parse_class_label(class_label: str) -> dict:
    """
    Parses a raw dataset class label into a structured dictionary.

    Examples:
        "Tomato___Late_blight"       → { plant: "Tomato", disease: "Late blight", status: "Diseased" }
        "Apple___healthy"            → { plant: "Apple",  disease: "None",        status: "Healthy"  }
        "Corn___Common_rust"         → { plant: "Corn",   disease: "Common rust", status: "Diseased" }

    Args:
        class_label: Raw label string from the dataset (e.g. "Tomato___Late_blight")

    Returns:
        dict with keys: plant, disease, status
    """
    # Split on the triple-underscore separator
    parts = class_label.split("___")

    # Extract and clean plant name (replace underscores with spaces)
    plant = parts[0].replace("_", " ").strip() if len(parts) >= 1 else "Unknown"

    if len(parts) >= 2:
        disease_raw = parts[1].strip()

        if "healthy" in disease_raw.lower():
            # Healthy case — no disease present
            disease = "None"
            status  = "Healthy"
        else:
            # Diseased case — clean up underscores
            disease = disease_raw.replace("_", " ")
            status  = "Diseased"
    else:
        # Malformed label — cannot determine disease
        disease = "Unknown"
        status  = "Unknown"

    return {
        "plant":   plant,
        "disease": disease,
        "status":  status
    }


# ──────────────────────────────────────────────────────────────
def preprocess_image(image_np: np.ndarray) -> np.ndarray:
    """
    Resize to 160x160, normalize to [0, 1], add batch dimension.
    Expects RGB numpy array as input.
    """
    img_resized   = cv2.resize(image_np, (160, 160))
    img_normalized = img_resized / 255.0
    img_batch      = np.expand_dims(img_normalized, axis=0)
    return img_batch


# ──────────────────────────────────────────────────────────────
# DUAL-STAGE PREDICTION FUNCTION
# ──────────────────────────────────────────────────────────────
def predict_image(image_np: np.ndarray) -> dict:
    """
    Two-stage inference pipeline:
      Stage 1 — binary_model     → Is the plant Healthy or Diseased?
      Stage 2 — multiclass_model → Always runs to identify plant species.
                                   For healthy: use binary confidence + species name.
                                   For diseased: use multi-class confidence + disease name.
    """
    img_batch = preprocess_image(image_np)

    # ── STAGE 1: Binary Classification ──────────────────────────
    if binary_model is None:
        return {"error": "Binary model not loaded."}

    binary_score   = float(binary_model.predict(img_batch, verbose=0)[0][0])
    is_healthy     = binary_score >= 0.5
    bin_confidence = binary_score if is_healthy else (1 - binary_score)

    # Safety check — uncertain binary prediction
    if bin_confidence < 0.6:
        return {
            "plant":      "Unknown",
            "status":     "Uncertain",
            "disease":    "Unknown",
            "confidence": round(float(bin_confidence), 2),
            "decision":   "Send to Expert"
        }

    # ── STAGE 2: Always run multi-class to identify plant species ─
    # Even for healthy plants — we need the species name from this model.
    if multiclass_model is None:
        return {"error": "Multi-class model not loaded."}

    probs         = multiclass_model.predict(img_batch, verbose=0)[0]
    idx           = int(np.argmax(probs))
    mc_confidence = float(np.max(probs))
    class_label   = CLASS_NAMES[idx]

    # Parse plant name (and disease) from multi-class label
    parsed = parse_class_label(class_label)
    plant  = parsed["plant"]    # e.g. "Apple", "Tomato", "Corn"

    # ── Healthy: trust binary status, use its confidence ────────
    if is_healthy:
        return {
            "plant":      plant,           # real species name from multi-class
            "status":     "Healthy",
            "disease":    "None",
            "confidence": round(float(bin_confidence), 2),
            "decision":   "No Action Required"
        }

    # ── Diseased: check multi-class confidence is reliable ───────
    if mc_confidence < 0.6:
        return {
            "plant":      plant,
            "status":     "Uncertain",
            "disease":    "Unknown",
            "confidence": round(mc_confidence, 2),
            "decision":   "Send to Expert"
        }

    disease = parsed["disease"]    # e.g. "Apple scab", "Late blight"

    if mc_confidence > 0.85:
        decision = "Alert Farmer"
    elif mc_confidence > 0.6:
        decision = "Monitor"
    else:
        decision = "Send to Expert"

    return {
        "plant":      plant,
        "status":     "Diseased",
        "disease":    disease,
        "confidence": round(mc_confidence, 2),
        "decision":   decision
    }


# ──────────────────────────────────────────────────────────────
# API ENDPOINT
# ──────────────────────────────────────────────────────────────
@app.post("/predict")
async def predict_disease(
    file:      UploadFile = File(...),
    latitude:  float      = Form(0.0),
    longitude: float      = Form(0.0)
):
    # Validate models are loaded
    if binary_model is None or multiclass_model is None:
        return {"error": "One or more models not loaded on server."}

    # Read and decode the uploaded image
    contents = await file.read()
    try:
        image_pil = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np  = np.array(image_pil)
    except Exception as e:
        return {"error": f"Invalid image format. Details: {e}"}

    # Run dual-stage prediction
    result = predict_image(image_np)

    # Append GPS coordinates to response
    result["latitude"]  = latitude
    result["longitude"] = longitude

    return result
