import os
import json
import time
import shutil
import random
import numpy as np
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import pandas as pd
from data_generators import create_data_generators
from source_split import DESTINATION_DATASET_DIRECTORY, ensure_source_split

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(PROJECT_ROOT, "original dataset")

img_size = (224, 224)
batch_size = 16

train_split = 0.8
val_split = 0.1
test_split = 0.1

source_dir = dataset_path
target_dir = DESTINATION_DATASET_DIRECTORY

#Dataset Cleaning
def clean_dataset(source_dir, classes, min_size=(50, 50)):
    removed = 0
    total = 0

    removed_base = os.path.join(source_dir, "removed_images")
    os.makedirs(removed_base, exist_ok=True)

    def move_rejected_file(src_path, cls_name, reason):
        target_dir = os.path.join(removed_base, "cleaning", reason, cls_name)
        os.makedirs(target_dir, exist_ok=True)
        base_name = os.path.basename(src_path)
        dest_path = os.path.join(target_dir, base_name)
        if os.path.exists(dest_path):
            stem, ext = os.path.splitext(base_name)
            dest_path = os.path.join(target_dir, f"{stem}_{int(time.time() * 1000)}{ext}")
        shutil.move(src_path, dest_path)

    for cls in classes:
        cls_path = os.path.join(source_dir, cls)
        removed_cls_path = os.path.join(removed_base, cls)
        os.makedirs(removed_cls_path, exist_ok=True)
        print(f"\nCleaning class: {cls}")

        for img_name in os.listdir(cls_path):
            img_path = os.path.join(cls_path, img_name)
            total += 1

            # Skip non-image files
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                move_rejected_file(img_path, cls, "non_image")
                removed += 1
                continue

            try:
                img = cv2.imread(img_path)

                # Corrupted image
                if img is None:
                    move_rejected_file(img_path, cls, "corrupted")
                    removed += 1
                    continue

                # Too small image
                h, w, _ = img.shape
                if h < min_size[0] or w < min_size[1]:
                    move_rejected_file(img_path, cls, "too_small")
                    removed += 1
                    continue

                # Nearly blank image
                if np.mean(img) < 5 or np.mean(img) > 250:
                    move_rejected_file(img_path, cls, "blank_or_overexposed")
                    removed += 1
                    continue

            except Exception as e:
                move_rejected_file(img_path, cls, "read_error")
                removed += 1

    print("\nDataset cleaning completed.")
    print(f"Total checked : {total}")
    print(f"Total removed : {removed}")

# Dynamically get class names from dataset directory (ignoring system/generated folders)
ignore_folders = {'train', 'val', 'test', 'removed_images', 'graphs'}
class_names = sorted([d for d in os.listdir(dataset_path) 
                        if os.path.isdir(os.path.join(dataset_path, d)) and d not in ignore_folders])

if not class_names:
    raise RuntimeError(
        f"No dataset classes found in '{dataset_path}'. "
        "Place class folders in the source dataset directory before training."
    )

# Clean raw dataset before splitting
clean_dataset(
    source_dir=source_dir,
    classes=class_names
)

# BLUR + DUPLICATE IMAGE CLEANING
import imagehash
from PIL import Image

def is_blurry(image_path, threshold=100):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return True
    lap_var = cv2.Laplacian(img, cv2.CV_64F).var()
    return lap_var < threshold

def clean_blur_and_duplicates(source_dir, classes):
    hash_dict = {}
    total = 0
    blurred = 0
    duplicate = 0

    for issue in ["blurred", "duplicate"]:
        for cls in classes:
            os.makedirs(os.path.join(source_dir, "removed_images", issue, cls), exist_ok=True)

    for cls in classes:
        cls_path = os.path.join(source_dir, cls)

        print(f"\nProcessing class: {cls}")

        for img_name in os.listdir(cls_path):
            img_path = os.path.join(cls_path, img_name)
            total += 1

            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            try:
                #BLUR CHECK
                if is_blurry(img_path):
                    shutil.move(
                        img_path,
                        os.path.join(source_dir, "removed_images", "blurred", cls, img_name)
                    )
                    blurred += 1
                    continue

                #DUPLICATE CHECK
                img = Image.open(img_path)
                img_hash = imagehash.phash(img)

                if img_hash in hash_dict:
                    shutil.move(
                        img_path,
                        os.path.join(source_dir, "removed_images", "duplicate", cls, img_name)
                    )
                    duplicate += 1
                else:
                    hash_dict[img_hash] = img_path

            except Exception:
                shutil.move(
                    img_path,
                    os.path.join(source_dir, "removed_images", "blurred", cls, img_name)
                )
                blurred += 1

    print("\nCLEANING SUMMARY")
    print(f"Total images checked : {total}")
    print(f"Blurred removed      : {blurred}")
    print(f"Duplicates removed   : {duplicate}")

clean_blur_and_duplicates(
    source_dir=source_dir,
    classes=class_names
)

# Create a unique directory for this training run
base_project_dir = os.path.dirname(dataset_path)
run_id = time.strftime("%Y%m%d_%H%M%S")
run_dir = os.path.join(base_project_dir, f"run_{run_id}")
os.makedirs(run_dir, exist_ok=True)

graph_dir = os.path.join(run_dir, "graphs")
os.makedirs(graph_dir, exist_ok=True)

classes = class_names

#Dataset Splitting
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)


def prepare_split_directories(target_dir, classes):
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(target_dir, split)
        if os.path.exists(split_dir):
            for entry in os.listdir(split_dir):
                entry_path = os.path.join(split_dir, entry)
                if os.path.isdir(entry_path):
                    shutil.rmtree(entry_path)
                else:
                    os.remove(entry_path)
        os.makedirs(split_dir, exist_ok=True)
        for cls in classes:
            os.makedirs(os.path.join(split_dir, cls), exist_ok=True)


def split_dataset_if_needed(source_dir, target_dir, classes, train_split, val_split):
    split_ratio_test = 1.0 - train_split - val_split
    split_manifest = ensure_source_split(source_dir, test_ratio=split_ratio_test, val_ratio=val_split)
    prepare_split_directories(target_dir, classes)

    for cls in classes:
        cls_path = os.path.join(source_dir, cls)
        if not os.path.exists(cls_path):
            continue
        for img in sorted(os.listdir(cls_path)):
            img_path = os.path.join(cls_path, img)
            if not img_path.lower().endswith(('.png', '.jpg', '.jpeg')) or not os.path.isfile(img_path):
                continue
            split_name = split_manifest.get(f"{cls}/{img}")
            if split_name is None:
                continue
            dest_dir = os.path.join(target_dir, split_name, cls)
            os.makedirs(dest_dir, exist_ok=True)
            shutil.copy2(img_path, os.path.join(dest_dir, img))

    print("Shared source split applied.")
    print(f"Train: {sum(1 for value in split_manifest.values() if value == 'train')}")
    print(f"Val:   {sum(1 for value in split_manifest.values() if value == 'val')}")
    print(f"Test:  {sum(1 for value in split_manifest.values() if value == 'test')}")

split_dataset_if_needed(source_dir, target_dir, classes, train_split, val_split)

#dataset distribution
train_path = os.path.join(target_dir, "train")

class_counts = {}
for cls in os.listdir(train_path):
    class_counts[cls] = len(os.listdir(os.path.join(train_path, cls)))

plt.figure(figsize=(15, 6))
plt.bar(class_counts.keys(), class_counts.values())
plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.title("Training Dataset Distribution")
plt.xticks(rotation=90, fontsize=6)
plt.tight_layout()
plt.savefig(os.path.join(graph_dir, "train_dataset_distribution.png"))
plt.show()

#Training, Validation & Test Data from data_generators.py
train_generator, val_generator, test_generator = create_data_generators(target_dir)

# Update the global `classes` variable so it matches the alphabetical index assignment generated by ImageDataGenerator
# e.g., {'diseased': 0, 'healthy': 1} maps to ['diseased', 'healthy']
classes = list(train_generator.class_indices.keys())

# Transfer Learning MODEL with MobileNetV2
input_shape = (224, 224, 3)

# Load the base model
base_model = MobileNetV2(
    input_shape=input_shape,
    include_top=False,
    weights='imagenet'
)

# Freeze the base model layers (no fine-tuning for baseline)
base_model.trainable = False

# Build the complete model
num_classes = len(class_names)
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(),
    Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
    Dropout(0.2),
    Dense(num_classes, activation='softmax', kernel_regularizer=tf.keras.regularizers.l2(1e-4))
])

#Compile the model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# Print class bindings to verify mapping mapping configuration
print("\nClass Indices Mapping:")
print(train_generator.class_indices)

print("\nTraining Samples per Class:")
for cls, idx in train_generator.class_indices.items():
    print(f"{cls}: {list(train_generator.classes).count(idx)}")

# Compute class weights to handle imbalance
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights_dict = dict(enumerate(class_weights))
print("\nComputed Class Weights:")
print(class_weights_dict)

#Model Training
epochs = 5
callbacks_phase1 = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ModelCheckpoint(
        filepath=os.path.join(run_dir, 'best_model_phase1.h5'),
        monitor='val_loss', mode='min', save_best_only=True
    )
]
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs,
    class_weight=class_weights_dict,
    callbacks=callbacks_phase1
)
model.save(os.path.join(run_dir, "model_baseline.h5"))

# --- FINE-TUNING PHASE ---

# 1. Fine-Tuning Setup: Unfreeze the top 50 layers
base_model.trainable = True

for layer in base_model.layers[:-50]:
    layer.trainable = False

for layer in base_model.layers[-50:]:
    layer.trainable = True

# Explicitly freeze all BatchNormalization layers during Phase 2 fine-tuning to maintain running statistic stability
for layer in base_model.layers:
    if isinstance(layer, BatchNormalization):
        layer.trainable = False

for layer in model.layers:
    if isinstance(layer, BatchNormalization):
        layer.trainable = False

# 2. Recompile Model with a very low learning rate
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 3. Add Callbacks
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    filepath=os.path.join(run_dir, 'best_model.h5'),
    monitor='val_loss',
    mode='min',
    save_best_only=True
)

# 4. Fine-Tuning Training Phase
print("\nStarting Fine-Tuning Phase...")
history_fine = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=5,
    callbacks=[early_stop, checkpoint],
    class_weight=class_weights_dict 
)

with open(os.path.join(run_dir, "history_fine.json"), "w") as f:
    json.dump(history_fine.history, f)

# 5. Load the best saved model after training
model = tf.keras.models.load_model(os.path.join(run_dir, 'best_model.h5'))
# -------------------------

# -----------------------------
# 14. ORGANIZE OUTPUT
# -----------------------------
report_dir = os.path.join(run_dir, "report_outputs")
report_graphs_dir = os.path.join(report_dir, "graphs")
report_tables_dir = os.path.join(report_dir, "tables")
sample_outputs_dir = os.path.join(report_dir, "sample_outputs")

os.makedirs(report_graphs_dir, exist_ok=True)
os.makedirs(report_tables_dir, exist_ok=True)
os.makedirs(sample_outputs_dir, exist_ok=True)

# -----------------------------
# 1. SAVE TRAINING HISTORY
# -----------------------------
with open(os.path.join(report_dir, "history_base.json"), "w") as f:
    json.dump(history.history, f)

with open(os.path.join(report_dir, "history_fine.json"), "w") as f:
    json.dump(history_fine.history, f)

# -----------------------------
# 2. COMBINED TRAINING GRAPHS
# -----------------------------
acc = history.history['accuracy'] + history_fine.history['accuracy']
val_acc = history.history['val_accuracy'] + history_fine.history['val_accuracy']
loss = history.history['loss'] + history_fine.history['loss']
val_loss = history.history['val_loss'] + history_fine.history['val_loss']
initial_epochs = len(history.history['accuracy'])

# Combined Accuracy
plt.figure()
plt.plot(acc, label='Training Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.axvline(x=initial_epochs-1, color='gray', linestyle='--', label='Start Fine-Tuning')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training + Fine-Tuning Accuracy')
plt.legend()
plt.savefig(os.path.join(report_graphs_dir, "combined_accuracy.png"))
plt.close()

# Combined Loss
plt.figure()
plt.plot(loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.axvline(x=initial_epochs-1, color='gray', linestyle='--', label='Start Fine-Tuning')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training + Fine-Tuning Loss')
plt.legend()
plt.savefig(os.path.join(report_graphs_dir, "combined_loss.png"))
plt.close()

# -----------------------------
# 6. TABLE I & II (ACCURACY & LOSS TABLES)
# -----------------------------
epochs_list = list(range(1, len(acc) + 1))
acc_df = pd.DataFrame({'Epoch': epochs_list, 'Train Accuracy': acc, 'Validation Accuracy': val_acc})
loss_df = pd.DataFrame({'Epoch': epochs_list, 'Train Loss': loss, 'Validation Loss': val_loss})
acc_df.to_csv(os.path.join(report_tables_dir, "training_accuracy_table.csv"), index=False)
loss_df.to_csv(os.path.join(report_tables_dir, "training_loss_table.csv"), index=False)

# -----------------------------
# MODEL EVALUATION PREPARATION
# -----------------------------
test_loss, test_accuracy = model.evaluate(test_generator)
y_true = test_generator.classes
y_pred_prob = model.predict(test_generator)
y_pred = np.argmax(y_pred_prob, axis=1)

# -----------------------------
# 3. PRECISION / RECALL / F1 GRAPH
# -----------------------------
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')

metrics = ["Precision", "Recall", "F1-Score"]
values = [precision, recall, f1]

plt.figure(figsize=(6, 4))
plt.bar(metrics, values)
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Precision, Recall and F1-Score")
for i, v in enumerate(values):
    plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(report_graphs_dir, "precision_recall_f1.png"))
plt.close()

# -----------------------------
# 4. FULL CONFUSION MATRIX
# -----------------------------
cm = confusion_matrix(y_true, y_pred)
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(14, 12))
plt.imshow(cm_normalized, cmap='Blues')
plt.title("Normalized Confusion Matrix (All Classes)")
plt.colorbar()

# Reduce labels automatically
n = max(1, len(classes)//15)
tick_marks = np.arange(len(classes))

plt.xticks(tick_marks[::n], classes[::n], rotation=45, ha='right', fontsize=8)
plt.yticks(tick_marks[::n], classes[::n], fontsize=8)

plt.ylabel("True Label")
plt.xlabel("Predicted Label")

plt.tight_layout()
plt.savefig(os.path.join(report_graphs_dir, "confusion_matrix_full.png"))
plt.close()

# -----------------------------
# 4.1 TOP-10 CONFUSION MATRIX
# -----------------------------
if num_classes > 10:
    class_counts = np.bincount(y_true)
    top_classes_idx = np.argsort(class_counts)[-10:]
    cm_top = cm[np.ix_(top_classes_idx, top_classes_idx)]
    classes_top = [classes[i] for i in top_classes_idx]
    cm_top_norm = cm_normalized[np.ix_(top_classes_idx, top_classes_idx)]

    plt.figure(figsize=(10, 8))
    plt.imshow(cm_top_norm, cmap='Blues')
    plt.title("Top-10 Classes Confusion Matrix")
    plt.colorbar()
    tick_marks_top = np.arange(len(classes_top))
    plt.xticks(tick_marks_top, classes_top, rotation=45, ha='right')
    plt.yticks(tick_marks_top, classes_top)
    for i in range(cm_top.shape[0]):
        for j in range(cm_top.shape[1]):
            plt.text(j, i, f"{cm_top_norm[i, j]*100:.1f}%",
                     ha="center", va="center",
                     color="white" if cm_top_norm[i, j] > 0.5 else "black",
                     fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(report_graphs_dir, "confusion_matrix_top10.png"))
    plt.close()

# -----------------------------
# 4.2 CLASS-WISE ACCURACY TABLE
# -----------------------------
class_totals = cm.sum(axis=1)

# IMPORTANT FIX: Safe division to prevent crashing if a class has 0 images
accuracy_per_class = np.divide(
    cm.diagonal(), 
    class_totals, 
    out=np.zeros_like(cm.diagonal(), dtype=float), 
    where=(class_totals != 0)
)

summary_df = pd.DataFrame({
    "Class": classes,
    "Accuracy": accuracy_per_class
})

summary_df = summary_df.sort_values(by="Accuracy", ascending=False)
summary_df.to_csv(os.path.join(report_tables_dir, "class_wise_accuracy.csv"), index=False)


# -----------------------------
# 12. TABLE VIII (CONFUSION MATRIX SUMMARY)
# -----------------------------
total_samples = np.sum(cm)
correct_preds = np.trace(cm)
incorrect_preds = total_samples - correct_preds

cm_summary_df = pd.DataFrame([{
    'Total Samples': total_samples,
    'Correct Predictions': correct_preds,
    'Incorrect Predictions': incorrect_preds,
    'Accuracy': test_accuracy
}])
cm_summary_df.to_csv(os.path.join(report_tables_dir, "confusion_summary.csv"), index=False)

# -----------------------------
# 7. TABLE III (CLASSIFICATION REPORT)
# -----------------------------
clf_report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
clf_df = pd.DataFrame(clf_report).transpose()
clf_df.to_csv(os.path.join(report_tables_dir, "classification_report.csv"), index=True)

# -----------------------------
# 5. DATASET DISTRIBUTION GRAPH & 9. TABLE V
# -----------------------------
train_path = os.path.join(target_dir, "train")
class_img_counts = {cls: len(os.listdir(os.path.join(train_path, cls))) for cls in os.listdir(train_path)}

plt.figure(figsize=(12, 6))
plt.bar(class_img_counts.keys(), class_img_counts.values())
plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.title("Training Dataset Distribution")
plt.xticks(rotation=45, ha='right', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(report_graphs_dir, "dataset_distribution.png"))
plt.close()

dataset_summary_df = pd.DataFrame(list(class_img_counts.items()), columns=['Class', 'Train Images'])
dataset_summary_df.to_csv(os.path.join(report_tables_dir, "dataset_summary.csv"), index=False)

# -----------------------------
# 8. TABLE IV (DATASET SPLIT)
# -----------------------------
split_counts = {}
for split in ["train", "val", "test"]:
    split_dir = os.path.join(target_dir, split)
    if os.path.exists(split_dir):
        split_counts[split] = sum([len(files) for r, d, files in os.walk(split_dir)])
split_df = pd.DataFrame(list(split_counts.items()), columns=['Split', 'Total Images'])
split_df.to_csv(os.path.join(report_tables_dir, "dataset_split.csv"), index=False)

# -----------------------------
# 10. TABLE VI (MODEL ARCHITECTURE)
# -----------------------------
with open(os.path.join(report_tables_dir, "model_architecture.txt"), "w", encoding="utf-8") as f:
    model.summary(print_fn=lambda x: f.write(x + '\n'))

# -----------------------------
# 11. TABLE VII (TRAINING CONFIG)
# -----------------------------
with open(os.path.join(report_tables_dir, "training_config.txt"), "w", encoding="utf-8") as f:
    f.write("Model name: MobileNetV2 (Transfer Learning)\n")
    f.write("Optimizer: Adam\n")
    f.write("Learning Rate (Phase 1): 0.001\n")
    f.write("Learning Rate (Phase 2): 1e-5\n")
    f.write(f"Batch Size: {batch_size}\n")
    f.write(f"Epochs (Phase 1): {epochs}\n")
    f.write(f"Epochs (Phase 2): 5\n")
    f.write("Unfrozen Layers: Top 50\n")
    f.write("Dropout Rate: 0.2\n")
    f.write("Loss function: categorical_crossentropy\n")
    f.write("Callbacks: EarlyStopping, ModelCheckpoint\n")

# -----------------------------
# 13. SAMPLE OUTPUT IMAGES
# -----------------------------
val_base_path = os.path.join(target_dir, "test")
all_test_images = []
for cls in classes:
    cls_path = os.path.join(val_base_path, cls)
    imgs = [os.path.join(cls_path, img) for img in os.listdir(cls_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
    all_test_images.extend(imgs)

random.shuffle(all_test_images)
sample_imgs = all_test_images[:5]

for i, img_path in enumerate(sample_imgs):
    img = load_img(img_path, target_size=img_size)
    img_array = img_to_array(img)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    pred_probs = model.predict(img_array)[0]
    pred_idx = np.argmax(pred_probs)
    conf = np.max(pred_probs)
    predicted_label = classes[pred_idx]
    
    true_label = os.path.basename(os.path.dirname(img_path))
    
    plt.figure()
    plt.imshow(img)
    plt.title(f"True: {true_label}\nPred: {predicted_label}\nConf: {conf*100:.1f}%")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(sample_outputs_dir, f"sample_prediction_{i+1}.png"))
    plt.close()

# -----------------------------
# 15. FINAL PRINT
# -----------------------------
print("\nAll report outputs generated successfully.")

# Final Inference Function (API Ready)
def predict_image(image):
    """
    Takes a cv2 image array as input and predicts the disease.
    Returns a formatted JSON-ready dictionary.
    """
    img = cv2.resize(image, (224, 224))
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    probs = model.predict(img)[0]
    idx = np.argmax(probs)
    class_label = classes[idx]
    confidence = float(np.max(probs))

    # Parse API format details
    parts = class_label.split("___")
    plant = parts[0].replace("_", " ") if len(parts) > 0 else class_label
    
    if len(parts) > 1:
        if "healthy" in parts[1].lower():
            status = "Healthy"
            disease = "None"
        else:
            status = "Diseased"
            disease = parts[1].replace("_", " ")
    else:
        status = "Unknown"
        disease = "Unknown"

    # Decision Logic (FIXED)
    if status == "Healthy":
        decision = "No Action Needed"
    else:
        if confidence > 0.85:
            decision = "Alert Farmer"
        elif confidence > 0.6:
            decision = "Monitor"
        else:
            decision = "Send to Expert"

    return {
        "plant": plant,
        "status": status,
        "disease": disease,
        "confidence": round(confidence, 2),
        "decision": decision
    }


# Validation Step 
val_base_path = os.path.join(target_dir, "val")
val_classes = os.listdir(val_base_path)
val_class = random.choice(val_classes)  
val_class_path = os.path.join(val_base_path, val_class)

val_images = [img for img in os.listdir(val_class_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]

if not val_images:
    raise ValueError("No images found in validation folder!")

selected_image = random.choice(val_images)
sample_image_path = os.path.join(val_class_path, selected_image)

print(f"\nSelected validation image: {sample_image_path}") 

# Read and process image for the inference function
test_image = cv2.imread(sample_image_path)
test_image = cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB) # Ensure RGB format matching training data

# Perform Prediction
api_output = predict_image(test_image)

print("\n--- UAV DECISION OUTPUT ---")
print(json.dumps(api_output, indent=2))
