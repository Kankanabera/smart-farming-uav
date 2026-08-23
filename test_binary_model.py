"""
Binary Model Tester — Healthy vs Diseased
Loads binary_model.h5 and tests on random images from dataset_binary.
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf

# ──────────────────────────────────────────────────────────────
# CONFIGURATION — Edit these paths if needed
# ──────────────────────────────────────────────────────────────
MODEL_PATH   = "binary_model.h5"          # Path to your trained binary model
DATASET_PATH = "C:/Desktop/minor project/dataset_binary"  # Healthy & Diseased folders
IMG_SIZE     = (224, 224)                 # Must match training size
NUM_IMAGES   = 6                          # How many random images to test

# ──────────────────────────────────────────────────────────────
# STEP 1: Load the trained model
# ──────────────────────────────────────────────────────────────
print("Loading model ...")
model = tf.keras.models.load_model(MODEL_PATH)
print(f"✅ Model loaded from: {MODEL_PATH}\n")

# ──────────────────────────────────────────────────────────────
# STEP 2: Collect random images from both classes
# ──────────────────────────────────────────────────────────────
valid_exts = (".jpg", ".jpeg", ".png")
all_images = []  # List of (image_path, true_label)

for class_name in ["Healthy", "Diseased"]:
    folder = os.path.join(DATASET_PATH, class_name)
    if not os.path.exists(folder):
        print(f"⚠️  Folder not found: {folder}")
        continue
    files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(valid_exts)
    ]
    # Tag each image with its true class label
    labeled = [(f, class_name) for f in files]
    all_images.extend(labeled)

# Shuffle and pick a random sample
random.shuffle(all_images)
selected = all_images[:NUM_IMAGES]
print(f"🎲 Randomly selected {len(selected)} images for testing.\n")

# ──────────────────────────────────────────────────────────────
# STEP 3: Predict and display results
# ──────────────────────────────────────────────────────────────
cols = 3
rows = (NUM_IMAGES + cols - 1) // cols   # Compute rows dynamically
plt.figure(figsize=(15, 5 * rows))

for i, (img_path, true_label) in enumerate(selected):
    try:
        # Open and preprocess image (same as training)
        img = Image.open(img_path).convert("RGB")
        img_resized = img.resize(IMG_SIZE)
        img_array = np.array(img_resized)
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
        img_batch = np.expand_dims(img_array, axis=0)      # Add batch dim

        # Get prediction (sigmoid output: 0=Diseased, 1=Healthy)
        raw_score = model.predict(img_batch, verbose=0)[0][0]

        # Interpret prediction
        # ImageDataGenerator assigns class indices alphabetically:
        # Diseased=0, Healthy=1
        if raw_score >= 0.5:
            predicted_label = "Healthy"
            confidence = raw_score * 100
        else:
            predicted_label = "Diseased"
            confidence = (1 - raw_score) * 100

        # Check if correct
        is_correct = (predicted_label == true_label)
        result_icon = "✅" if is_correct else "❌"

        # Display
        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(img_resized)
        ax.axis("off")

        title_color = "green" if is_correct else "red"
        ax.set_title(
            f"{result_icon} Pred: {predicted_label}\n"
            f"True: {true_label}\n"
            f"Confidence: {confidence:.1f}%",
            color=title_color,
            fontsize=10,
            fontweight='bold'
        )

        print(f"[{i+1}/{NUM_IMAGES}] {os.path.basename(img_path)}")
        print(f"   True Label : {true_label}")
        print(f"   Predicted  : {predicted_label}")
        print(f"   Confidence : {confidence:.1f}%")
        print(f"   Result     : {'CORRECT ✅' if is_correct else 'WRONG ❌'}\n")

    except Exception as e:
        print(f"⚠️  Skipped {img_path}: {e}")

plt.suptitle("Binary Model Predictions — Healthy vs Diseased", fontsize=16, fontweight='bold')
plt.tight_layout()

# Save the results grid
output_path = "binary_test_results.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight')
plt.show()
print(f"\n📊 Results grid saved to: {output_path}")
