"""
Multi-Task Plant Disease Model Trainer
Single MobileNetV2 backbone with two heads:
- binary_head: Healthy vs Diseased
- multiclass_head: 33-way class prediction
"""

import json
import os
import random
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS_PHASE1 = 12
EPOCHS_PHASE2 = 4
UNFREEZE_LAYERS = 12
MODEL_NAME = "multitask_model.h5"
BEST_MODEL_NAME = "best_multitask_model.h5"
MAHALANOBIS_STATS_NAME = "multitask_mahalanobis.npz"

RUN_DIR = PROJECT_ROOT / f"run_multitask_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
RUN_DIR.mkdir(parents=True, exist_ok=True)


def class_is_healthy_vector(class_names: list[str]) -> np.ndarray:
    return np.array([1.0 if "healthy" in name.lower() else 0.0 for name in class_names], dtype=np.float32)


def make_base_generators():
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2],
        horizontal_flip=True,
    )
    eval_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
    )

    train_gen = train_datagen.flow_from_directory(
        str(DATASET_ROOT / "train"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
    )
    val_gen = eval_datagen.flow_from_directory(
        str(DATASET_ROOT / "val"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )
    test_gen = eval_datagen.flow_from_directory(
        str(DATASET_ROOT / "test"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )
    return train_gen, val_gen, test_gen


def make_train_eval_generator():
    eval_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
    )
    return eval_datagen.flow_from_directory(
        str(DATASET_ROOT / "train"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )


def wrap_multitask(
    base_gen,
    healthy_by_index: np.ndarray,
    binary_class_weights: dict[int, float] | None = None,
    multiclass_class_weights: dict[int, float] | None = None,
):
    while True:
        x_batch, y_multiclass = next(base_gen)
        class_index = np.argmax(y_multiclass, axis=1)
        y_binary = healthy_by_index[class_index].astype(np.float32).reshape(-1, 1)
        targets = (y_binary, y_multiclass)
        if binary_class_weights is None or multiclass_class_weights is None:
            yield x_batch, targets
            continue

        sw_binary = np.array([binary_class_weights[int(label)] for label in y_binary[:, 0]], dtype=np.float32)
        sw_multiclass = np.array([multiclass_class_weights[int(label)] for label in class_index], dtype=np.float32)
        yield x_batch, targets, (sw_binary, sw_multiclass)


def build_model(num_classes: int):
    inputs = Input(shape=(224, 224, 3))
    base_model = MobileNetV2(include_top=False, weights="imagenet", input_tensor=inputs)
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D(name="bottleneck_gap")(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = Dropout(0.5)(x)

    binary_head = Dense(1, activation="sigmoid", name="binary_head")(x)
    multiclass_head = Dense(num_classes, activation=None, name="multiclass_head")(x)

    model = Model(inputs=inputs, outputs=[binary_head, multiclass_head])
    return model, base_model


def compile_model(model: Model, lr: float):
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss=[
            "binary_crossentropy",
            tf.keras.losses.CategoricalCrossentropy(from_logits=True),
        ],
        metrics={
            "binary_head": ["accuracy"],
            "multiclass_head": ["accuracy"],
        },
        loss_weights=[1.0, 1.0],
    )


def compute_mahalanobis_stats(model: Model, train_eval_gen, num_classes: int):
    feature_extractor = Model(
        inputs=model.input,
        outputs=model.get_layer("bottleneck_gap").output,
        name="bottleneck_feature_extractor",
    )

    features = feature_extractor.predict(train_eval_gen, verbose=1)
    class_indices = train_eval_gen.classes

    class_means = np.zeros((num_classes, features.shape[1]), dtype=np.float32)
    for class_idx in range(num_classes):
        class_features = features[class_indices == class_idx]
        if len(class_features) == 0:
            continue
        class_means[class_idx] = np.mean(class_features, axis=0)

    cov = np.cov(features, rowvar=False)
    # Compute diagonal covariance (robust Normalized Euclidean Distance) to prevent high-dimensional singularity
    diag_vars = np.diag(cov)
    precision = np.diag(1.0 / (diag_vars + 1e-5)).astype(np.float32)

    min_distances = []
    for feat in features:
        deltas = class_means - feat
        dists = np.einsum("bi,ij,bj->b", deltas, precision, deltas)
        min_distances.append(float(np.min(dists)))

    threshold = float(np.percentile(min_distances, 99.0))
    return class_means, precision, threshold


def combine_metric(history_phase1, history_phase2, key: str):
    return history_phase1.history.get(key, []) + history_phase2.history.get(key, [])


def fit_temperature(model: Model, val_gen, class_count: int) -> float:
    val_gen.reset()
    predictions = model.predict(val_gen, steps=len(val_gen), verbose=0)
    logits = np.asarray(predictions[1])
    labels = val_gen.classes[:len(logits)]
    candidates = [0.5, 1.0, 1.5, 2.0, 3.0]
    losses = []
    for temperature in candidates:
        scaled = logits / temperature
        scaled -= np.max(scaled, axis=1, keepdims=True)
        log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
        losses.append(float(-np.mean(log_probs[np.arange(len(labels)), labels])))
    fitted = candidates[int(np.argmin(losses))]
    print(f"Temperature calibration: {dict(zip(candidates, losses))}; selected {fitted}")
    return fitted


def save_plots(history1, history2):
    keys = [
        ("multiclass_head_accuracy", "val_multiclass_head_accuracy", "multitask_multiclass_accuracy.png", "Multi-class Accuracy"),
        ("binary_head_accuracy", "val_binary_head_accuracy", "multitask_binary_accuracy.png", "Binary Accuracy"),
        ("loss", "val_loss", "multitask_total_loss.png", "Total Loss"),
    ]

    for train_key, val_key, filename, title in keys:
        train_values = combine_metric(history1, history2, train_key)
        val_values = combine_metric(history1, history2, val_key)
        if not train_values or not val_values:
            continue

        epochs = range(1, len(train_values) + 1)
        phase_split = len(history1.history.get(train_key, []))

        plt.figure(figsize=(10, 5))
        plt.plot(epochs, train_values, "b-o", label=f"Train {title}", linewidth=2)
        plt.plot(epochs, val_values, "r-o", label=f"Val {title}", linewidth=2)
        if phase_split > 0:
            plt.axvline(x=phase_split, color="gray", linestyle="--", label="Fine-tuning starts")
        plt.title(f"Multi-task Model - {title}")
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(RUN_DIR / filename)
        plt.close()


def main():
    print(f"Output directory: {RUN_DIR}")

    train_gen, val_gen, test_gen = make_base_generators()
    train_eval_gen = make_train_eval_generator()
    class_names = [name for name, _ in sorted(train_gen.class_indices.items(), key=lambda item: item[1])]
    num_classes = len(class_names)
    healthy_by_index = class_is_healthy_vector(class_names)
    print(f"Multitask train class_indices: {train_gen.class_indices}")
    print(f"Multitask CLASS_NAMES order: {class_names}")
    metadata_path = PROJECT_ROOT / "multitask_metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as metadata_file:
            previous_class_names = json.load(metadata_file).get("class_names", [])
        print(f"Metadata CLASS_NAMES order: {previous_class_names}")
        print(f"Generator order matches metadata: {class_names == previous_class_names}")

    multiclass_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(train_gen.classes), y=train_gen.classes
    )
    multiclass_class_weights = dict(enumerate(multiclass_weights))
    binary_labels = healthy_by_index[train_gen.classes].astype(np.int32)
    binary_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(binary_labels), y=binary_labels
    )
    binary_class_weights = dict(enumerate(binary_weights))

    model, base_model = build_model(num_classes)
    model.summary()

    train_mtask = wrap_multitask(
        train_gen, healthy_by_index, binary_class_weights, multiclass_class_weights
    )
    val_mtask = wrap_multitask(val_gen, healthy_by_index)
    test_mtask = wrap_multitask(test_gen, healthy_by_index)

    compile_model(model, lr=1e-3)
    callbacks_p1 = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        ModelCheckpoint(
            str(RUN_DIR / "best_multitask_phase1.h5"),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history1 = model.fit(
        train_mtask,
        steps_per_epoch=len(train_gen),
        epochs=EPOCHS_PHASE1,
        validation_data=val_mtask,
        validation_steps=len(val_gen),
        callbacks=callbacks_p1,
        verbose=1,
    )

    base_model.trainable = True
    for layer in base_model.layers[:-UNFREEZE_LAYERS]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    compile_model(model, lr=1e-5)
    callbacks_p2 = [
        EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True, verbose=1),
        ModelCheckpoint(
            str(RUN_DIR / BEST_MODEL_NAME),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history2 = model.fit(
        train_mtask,
        steps_per_epoch=len(train_gen),
        epochs=EPOCHS_PHASE2,
        validation_data=val_mtask,
        validation_steps=len(val_gen),
        callbacks=callbacks_p2,
        verbose=1,
    )

    model.save(RUN_DIR / MODEL_NAME)

    class_means, precision, mahal_threshold = compute_mahalanobis_stats(model, train_eval_gen, num_classes)
    np.savez(
        RUN_DIR / MAHALANOBIS_STATS_NAME,
        class_means=class_means,
        precision=precision,
        threshold=np.array([mahal_threshold], dtype=np.float32),
    )

    test_results = model.evaluate(test_mtask, steps=len(test_gen), verbose=1)
    metrics_map = dict(zip(model.metrics_names, test_results))
    temperature = fit_temperature(model, val_gen, num_classes)

    save_plots(history1, history2)

    metadata = {
        "class_names": class_names,
        "healthy_class_indices": [idx for idx, name in enumerate(class_names) if "healthy" in name.lower()],
        "img_size": list(IMG_SIZE),
        "unfreeze_layers": UNFREEZE_LAYERS,
        "epochs_phase1": EPOCHS_PHASE1,
        "epochs_phase2": EPOCHS_PHASE2,
        "mahalanobis_threshold": mahal_threshold,
        "test_metrics": metrics_map,
        "temperature": temperature,
    }
    with open(RUN_DIR / "multitask_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Copy primary model and metadata to project root for API usage.
    model.save(PROJECT_ROOT / BEST_MODEL_NAME)
    np.savez(
        PROJECT_ROOT / MAHALANOBIS_STATS_NAME,
        class_means=class_means,
        precision=precision,
        threshold=np.array([mahal_threshold], dtype=np.float32),
    )
    with open(PROJECT_ROOT / "multitask_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Training complete.")
    print(f"Saved model: {RUN_DIR / BEST_MODEL_NAME}")
    print(f"Saved metadata: {RUN_DIR / 'multitask_metadata.json'}")


if __name__ == "__main__":
    main()
