"""
Binary Plant Disease Classifier — Healthy vs Diseased
Model: MobileNetV2 (Transfer Learning)
Dataset: dataset_binary/Healthy & dataset_binary/Diseased
"""

import os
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
import shutil

# ──────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────
BINARY_DATASET = "C:/Desktop/minor project/dataset_binary"
SPLIT_DATASET  = "C:/Desktop/minor project/dataset_binary_split"  # temp split folder
IMG_SIZE       = (160, 160)
BATCH_SIZE     = 32
EPOCHS_PHASE1  = 5
EPOCHS_PHASE2  = 5
UNFREEZE_LAYERS = 30
MODEL_SAVE_PATH = "binary_model.h5"

# Timestamped output directory to preserve historical runs
RUN_DIR = f"run_binary_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(RUN_DIR, exist_ok=True)
print(f"\n📁 Output directory: {RUN_DIR}")

# ──────────────────────────────────────────────────────────────
# STEP 1: SPLIT DATASET (70 / 15 / 15)
# ──────────────────────────────────────────────────────────────
def split_dataset(src, dst, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Splits images from each class folder into train/val/test sub-splits.
    Copies files — never moves/modifies originals.
    """
    if os.path.exists(dst):
        print("⚠️  Split folder already exists — reusing it. Delete to re-split.")
        return

    print("\n🔀 Splitting dataset into train / val / test ...")
    for class_name in ["Healthy", "Diseased"]:
        src_class = os.path.join(src, class_name)
        images = [
            f for f in os.listdir(src_class)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        np.random.seed(seed)
        np.random.shuffle(images)

        n      = len(images)
        n_test = int(n * test_ratio)
        n_val  = int(n * val_ratio)

        splits = {
            "test":  images[:n_test],
            "val":   images[n_test:n_test + n_val],
            "train": images[n_test + n_val:]
        }

        for split, files in splits.items():
            dst_dir = os.path.join(dst, split, class_name)
            os.makedirs(dst_dir, exist_ok=True)
            for f in files:
                shutil.copy2(os.path.join(src_class, f), os.path.join(dst_dir, f))
            print(f"  {class_name} / {split:5s}: {len(files)} images")

    print("✅ Split complete.\n")


split_dataset(BINARY_DATASET, SPLIT_DATASET)

# ──────────────────────────────────────────────────────────────
# STEP 2: DATA GENERATORS
# ──────────────────────────────────────────────────────────────

# Training generator — augmentation applied
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    horizontal_flip=True,
    zoom_range=0.2
)

# Val / Test — only rescale, no augmentation
val_test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    os.path.join(SPLIT_DATASET, "train"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=True
)

val_gen = val_test_datagen.flow_from_directory(
    os.path.join(SPLIT_DATASET, "val"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

test_gen = val_test_datagen.flow_from_directory(
    os.path.join(SPLIT_DATASET, "test"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

print(f"Training   samples: {train_gen.samples}")
print(f"Validation samples: {val_gen.samples}")
print(f"Test       samples: {test_gen.samples}")

# ──────────────────────────────────────────────────────────────
# STEP 3: BUILD MODEL
# ──────────────────────────────────────────────────────────────
print("\n🏗️  Building MobileNetV2 binary model ...")

base_model = MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Freeze for Phase 1

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')   # Binary output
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
    verbose=1
)

# ──────────────────────────────────────────────────────────────
# STEP 5: PHASE 2  — Fine-tune last 30 layers
# ──────────────────────────────────────────────────────────────
print(f"\n🔧 PHASE 2: Fine-tuning last {UNFREEZE_LAYERS} layers ...")

base_model.trainable = True
for layer in base_model.layers[:-UNFREEZE_LAYERS]:
    layer.trainable = False

print(f"Trainable layers: {sum(1 for l in model.layers if l.trainable)}")

checkpoint_path_p2 = os.path.join(RUN_DIR, "best_binary_model.h5")
callbacks_p2 = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1),
    ModelCheckpoint(checkpoint_path_p2, monitor='val_accuracy', save_best_only=True, verbose=1)
]

model.compile(
    optimizer=Adam(learning_rate=5e-6),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_gen,
    epochs=EPOCHS_PHASE2,
    validation_data=val_gen,
    callbacks=callbacks_p2,
    verbose=1
)

# ──────────────────────────────────────────────────────────────
# STEP 6: SAVE FINAL MODEL
# ──────────────────────────────────────────────────────────────
final_model_path = os.path.join(RUN_DIR, MODEL_SAVE_PATH)
model.save(final_model_path)
print(f"\n💾 Model saved: {final_model_path}")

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
    f.write(f"Learning Rate (Phase 2): 5e-6\n")
    f.write(f"Epochs (Phase 1): {EPOCHS_PHASE1}\n")
    f.write(f"Epochs (Phase 2): {EPOCHS_PHASE2}\n")
    f.write(f"Unfrozen Layers: Last {UNFREEZE_LAYERS}\n")
    f.write(f"Dropout Rate: 0.2\n")
    f.write(f"Loss Function: binary_crossentropy\n")
    f.write(f"Callbacks: EarlyStopping, ModelCheckpoint\n")
    f.write("=" * 50 + "\n")
    f.write(f"Train Accuracy      : {final_train_acc * 100:.2f}%\n")
    f.write(f"Validation Accuracy : {final_val_acc   * 100:.2f}%\n")
    f.write(f"Test Accuracy       : {test_acc         * 100:.2f}%\n")
    f.write(f"Test Loss           : {test_loss:.4f}\n")

print(f"\n📋 Training config saved: {config_path}")
print(f"\n✅ All done. Check your '{RUN_DIR}' folder for all outputs!")
