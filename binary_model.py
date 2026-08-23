"""
Binary Plant Disease Classifier — Healthy vs Diseased
Model: MobileNetV2 (Transfer Learning)
Dataset: dataset_binary/Healthy & dataset_binary/Diseased
"""

import os
import json
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, BatchNormalization, Dense, Dropout
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import shutil

from pathlib import Path
from source_split import ensure_source_split

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# ──────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DATASET = str(PROJECT_ROOT / "original dataset")
BINARY_DATASET = str(PROJECT_ROOT / "dataset_binary")
IMG_SIZE       = (224, 224)
BATCH_SIZE     = 32
EPOCHS_PHASE1  = 12
EPOCHS_PHASE2  = 4
UNFREEZE_LAYERS = 12
MODEL_SAVE_PATH = "binary_model.h5"

# Timestamped output directory to preserve historical runs
RUN_DIR = f"run_binary_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(RUN_DIR, exist_ok=True)
print(f"\n📁 Output directory: {RUN_DIR}")

# ──────────────────────────────────────────────────────────────
# STEP 1: USE THE SHARED SOURCE-LEVEL SPLIT
# ──────────────────────────────────────────────────────────────
def prepare_binary_splits(dataset_root):
    manifest = ensure_source_split(SOURCE_DATASET, test_ratio=0.1, val_ratio=0.1)
    for split_name in ["train", "val", "test"]:
        for class_name in ["Healthy", "Diseased"]:
            split_dir = os.path.join(dataset_root, split_name, class_name)
            os.makedirs(split_dir, exist_ok=True)
            for existing in os.listdir(split_dir):
                path = os.path.join(split_dir, existing)
                if os.path.isfile(path):
                    os.remove(path)

    for folder_name in sorted(os.listdir(SOURCE_DATASET)):
        class_path = os.path.join(SOURCE_DATASET, folder_name)
        if not os.path.isdir(class_path) or folder_name in {"train", "val", "test", "removed_images", "graphs"}:
            continue
        is_healthy = "healthy" in folder_name.lower()
        for image_name in sorted(os.listdir(class_path)):
            if not image_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            rel_path = f"{folder_name}/{image_name}"
            split_name = manifest.get(rel_path)
            if split_name is None:
                continue
            src_image = os.path.join(class_path, image_name)
            target_dir = os.path.join(dataset_root, split_name, "Healthy" if is_healthy else "Diseased")
            os.makedirs(target_dir, exist_ok=True)
            safe_name = f"{folder_name}_{image_name}"
            shutil.copy2(src_image, os.path.join(target_dir, safe_name))

    print("✅ Shared source split applied to binary dataset.\n")


prepare_binary_splits(BINARY_DATASET)

# ──────────────────────────────────────────────────────────────
# STEP 2: DATA GENERATORS
# ──────────────────────────────────────────────────────────────

# Training generator — augmentation applied
train_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True,
    zoom_range=0.2
)

# Val / Test — only rescale, no augmentation
val_test_datagen = ImageDataGenerator(preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input)

train_gen = train_datagen.flow_from_directory(
    os.path.join(BINARY_DATASET, "train"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=True
)

val_gen = val_test_datagen.flow_from_directory(
    os.path.join(BINARY_DATASET, "val"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

test_gen = val_test_datagen.flow_from_directory(
    os.path.join(BINARY_DATASET, "test"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

print(f"Training   samples: {train_gen.samples}")
print(f"Validation samples: {val_gen.samples}")
print(f"Test       samples: {test_gen.samples}")
print(f"Binary train class_indices: {train_gen.class_indices}")
metadata_path = PROJECT_ROOT / "multitask_metadata.json"
if metadata_path.exists():
    with open(metadata_path, "r", encoding="utf-8") as metadata_file:
        metadata_class_names = json.load(metadata_file).get("class_names", [])
    print(f"Multitask metadata CLASS_NAMES: {metadata_class_names}")
    print("Binary/multitask healthy mapping matches metadata: "
          f"{set(name for name, index in train_gen.class_indices.items() if index == 1) == {'Healthy'} and any('healthy' in name.lower() for name in metadata_class_names)}")

classes_arr = np.array(train_gen.classes, dtype=np.int32)
unique_cls, counts = np.unique(classes_arr, return_counts=True)
total_samples = len(classes_arr)
n_classes = len(unique_cls)

class_weights_dict = {
    int(cls): float(total_samples / (n_classes * count))
    for cls, count in zip(unique_cls, counts)
}
print(f"Class weights: {class_weights_dict}")

# ──────────────────────────────────────────────────────────────
# STEP 3: BUILD MODEL
# ──────────────────────────────────────────────────────────────
print("\n🏗️  Building MobileNetV2 binary model ...")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Freeze for Phase 1

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(),
    Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    Dropout(0.5),
    Dense(1, activation='sigmoid', kernel_regularizer=tf.keras.regularizers.l2(1e-4))   # Binary output
])

model.summary()

# ──────────────────────────────────────────────────────────────
# STEP 4: PHASE 1  — Train top layers only
# ──────────────────────────────────────────────────────────────
print("\n🚀 PHASE 1: Training with frozen base model ...")

checkpoint_path_p1 = os.path.join(RUN_DIR, "best_binary_phase1.h5")
callbacks_p1 = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1),
    ModelCheckpoint(checkpoint_path_p1, monitor='val_accuracy', save_best_only=True, verbose=1)
]

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history1 = model.fit(
    train_gen,
    epochs=EPOCHS_PHASE1,
    validation_data=val_gen,
    callbacks=callbacks_p1,
    class_weight=class_weights_dict,
    verbose=1
)

# ──────────────────────────────────────────────────────────────
# STEP 5: PHASE 2  — Fine-tune only the final MobileNetV2 tail
# ──────────────────────────────────────────────────────────────
print(f"\n🔧 PHASE 2: Fine-tuning last {UNFREEZE_LAYERS} layers ...")

base_model.trainable = True
for layer in base_model.layers[:-UNFREEZE_LAYERS]:
    layer.trainable = False

# Keep BatchNorm frozen during fine-tuning to avoid unstable running statistics.
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print(f"Trainable layers: {sum(1 for l in model.layers if l.trainable)}")

checkpoint_path_p2 = os.path.join(RUN_DIR, "best_binary_model.h5")
callbacks_p2 = [
    EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True, verbose=1),
    ModelCheckpoint(checkpoint_path_p2, monitor='val_accuracy', save_best_only=True, verbose=1)
]

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_gen,
    epochs=EPOCHS_PHASE2,
    validation_data=val_gen,
    callbacks=callbacks_p2,
    class_weight=class_weights_dict,
    verbose=1
)

# ──────────────────────────────────────────────────────────────
# STEP 6: SAVE FINAL MODEL
# ──────────────────────────────────────────────────────────────
final_model_path = os.path.join(RUN_DIR, MODEL_SAVE_PATH)
model.save(final_model_path)
model.save(PROJECT_ROOT / MODEL_SAVE_PATH)
print(f"\n💾 Model saved: {final_model_path}")
print(f"💾 Model copied to project root: {PROJECT_ROOT / MODEL_SAVE_PATH}")

# ──────────────────────────────────────────────────────────────
# STEP 7: GENERATE ACCURACY & LOSS GRAPHS
# ──────────────────────────────────────────────────────────────

# Combine histories from both phases
def combine_histories(h1, h2, key):
    return h1.history[key] + h2.history[key]

train_acc  = combine_histories(history1, history2, 'accuracy')
val_acc    = combine_histories(history1, history2, 'val_accuracy')
train_loss = combine_histories(history1, history2, 'loss')
val_loss   = combine_histories(history1, history2, 'val_loss')
epochs     = range(1, len(train_acc) + 1)

# Phase boundary marker
phase_split = len(history1.history['accuracy'])

# — Accuracy Graph —
plt.figure(figsize=(10, 5))
plt.plot(epochs, train_acc, 'b-o', label='Train Accuracy', linewidth=2)
plt.plot(epochs, val_acc,   'r-o', label='Val Accuracy',   linewidth=2)
plt.axvline(x=phase_split, color='gray', linestyle='--', label='Fine-tuning starts')
plt.title('Binary Model — Training & Validation Accuracy', fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
acc_path = os.path.join(RUN_DIR, "binary_accuracy.png")
plt.savefig(acc_path)
plt.close()
print(f"📊 Accuracy graph saved: {acc_path}")

# — Loss Graph —
plt.figure(figsize=(10, 5))
plt.plot(epochs, train_loss, 'b-o', label='Train Loss', linewidth=2)
plt.plot(epochs, val_loss,   'r-o', label='Val Loss',   linewidth=2)
plt.axvline(x=phase_split, color='gray', linestyle='--', label='Fine-tuning starts')
plt.title('Binary Model — Training & Validation Loss', fontsize=14)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
loss_path = os.path.join(RUN_DIR, "binary_loss.png")
plt.savefig(loss_path)
plt.close()
print(f"📊 Loss graph saved: {loss_path}")

# ──────────────────────────────────────────────────────────────
# STEP 8: EVALUATE ON TEST SET
# ──────────────────────────────────────────────────────────────
print("\n🧪 Evaluating on Test Set ...")
test_gen.reset()
test_loss, test_acc = model.evaluate(test_gen, verbose=1)

# Final training & val accuracy (last epoch)
final_train_acc = train_acc[-1]
final_val_acc   = val_acc[-1]

print("\n" + "=" * 45)
print("  BINARY CLASSIFICATION — FINAL RESULTS")
print("=" * 45)
print(f"  Train Accuracy      : {final_train_acc * 100:.2f}%")
print(f"  Validation Accuracy : {final_val_acc   * 100:.2f}%")
print(f"  Test Accuracy       : {test_acc         * 100:.2f}%")
print(f"  Test Loss           : {test_loss:.4f}")
print("=" * 45)

# ──────────────────────────────────────────────────────────────
# STEP 9: SAVE TRAINING CONFIG LOG
# ──────────────────────────────────────────────────────────────
config_path = os.path.join(RUN_DIR, "binary_training_config.txt")
with open(config_path, "w", encoding="utf-8") as f:
    f.write("Binary Plant Disease Classifier — Training Config\n")
    f.write("=" * 50 + "\n")
    f.write("Model: MobileNetV2 (Transfer Learning)\n")
    f.write("Task: Binary Classification (Healthy vs Diseased)\n")
    f.write(f"Input Size: {IMG_SIZE}\n")
    f.write(f"Batch Size: {BATCH_SIZE}\n")
    f.write(f"Optimizer: Adam\n")
    f.write(f"Learning Rate (Phase 1): 0.001\n")
    f.write(f"Learning Rate (Phase 2): 1e-5\n")
    f.write(f"Epochs (Phase 1): {EPOCHS_PHASE1}\n")
    f.write(f"Epochs (Phase 2): {EPOCHS_PHASE2}\n")
    f.write(f"Unfrozen Layers: Last {UNFREEZE_LAYERS}\n")
    f.write(f"Dropout Rate: 0.5\n")
    f.write(f"L2 Regularization: 1e-4 on Dense layers\n")
    f.write(f"Phase 2 BatchNorm frozen: True\n")
    f.write(f"Class Weights: {class_weights_dict}\n")
    f.write(f"Loss Function: binary_crossentropy\n")
    f.write(f"Callbacks: EarlyStopping, ModelCheckpoint\n")
    f.write("=" * 50 + "\n")
    f.write(f"Train Accuracy      : {final_train_acc * 100:.2f}%\n")
    f.write(f"Validation Accuracy : {final_val_acc   * 100:.2f}%\n")
    f.write(f"Test Accuracy       : {test_acc         * 100:.2f}%\n")
    f.write(f"Test Loss           : {test_loss:.4f}\n")

print(f"\n📋 Training config saved: {config_path}")
print(f"\n✅ All done. Check your '{RUN_DIR}' folder for all outputs!")
