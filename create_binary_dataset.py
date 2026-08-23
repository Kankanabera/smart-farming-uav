import os
import shutil
from pathlib import Path

from PIL import Image

from source_split import ensure_source_split

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_PATH = str(PROJECT_ROOT / "original dataset")
TARGET_PATH = str(PROJECT_ROOT / "dataset_binary")

# Folders to explicitly skip (Case-Sensitive as requested)
SKIP_FOLDERS = ["train", "val", "test", "removed_images", "graphs"]
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _clear_split_dirs(target_root):
    for split_name in ["train", "val", "test"]:
        split_dir = Path(target_root) / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)
        (split_dir / "Healthy").mkdir(parents=True, exist_ok=True)
        (split_dir / "Diseased").mkdir(parents=True, exist_ok=True)


def create_binary_dataset():
    """
    Copies images from the multi-class dataset into a new Binary structure:
    Healthy/ vs Diseased/ using the same source-level split manifest.
    """
    manifest = ensure_source_split(SOURCE_PATH, test_ratio=0.1, val_ratio=0.1)
    _clear_split_dirs(TARGET_PATH)

    count_healthy = {"train": 0, "val": 0, "test": 0}
    count_diseased = {"train": 0, "val": 0, "test": 0}
    copied_names = set()

    print(f"--- Starting Binary Dataset Creation ---")
    print(f"Source: {SOURCE_PATH}")
    print(f"Target: {TARGET_PATH}\n")

    for folder_name in sorted(os.listdir(SOURCE_PATH)):
        folder_path = os.path.join(SOURCE_PATH, folder_name)
        if not os.path.isdir(folder_path):
            continue
        if folder_name in SKIP_FOLDERS:
            print(f"Skipping: {folder_name}")
            continue

        is_healthy = "healthy" in folder_name.lower()
        print(f"Processing: {folder_name} -> {'Healthy' if is_healthy else 'Diseased'}")

        for img_name in sorted(os.listdir(folder_path)):
            if not img_name.lower().endswith(VALID_EXTENSIONS):
                continue

            rel_path = f"{folder_name}/{img_name}"
            split_name = manifest.get(rel_path)
            if split_name is None:
                continue

            src_img_path = os.path.join(folder_path, img_name)
            target_category_dir = Path(TARGET_PATH) / split_name / ("Healthy" if is_healthy else "Diseased")
            target_category_dir.mkdir(parents=True, exist_ok=True)
            safe_name = f"{folder_name}_{img_name}"
            copy_key = (split_name, "Healthy" if is_healthy else "Diseased", safe_name)
            if copy_key in copied_names:
                raise RuntimeError(f"Duplicate binary filename generated: {safe_name}")
            copied_names.add(copy_key)
            dest_img_path = target_category_dir / safe_name

            try:
                with Image.open(src_img_path) as img:
                    img.verify()
                shutil.copy2(src_img_path, dest_img_path)
                if is_healthy:
                    count_healthy[split_name] += 1
                else:
                    count_diseased[split_name] += 1
            except Exception as e:
                print(f"   [Error] Skipping corrupted file: {img_name} ({e})")

    print("\n" + "="*40)
    print("BINARY DATASET CREATION COMPLETE")
    print("="*40)
    for split_name in ["train", "val", "test"]:
        total = count_healthy[split_name] + count_diseased[split_name]
        print(f"{split_name.title():<5} | Healthy: {count_healthy[split_name]:>4} | Diseased: {count_diseased[split_name]:>4} | Total: {total:>4}")
    print("="*40)


def verify_dataset():
    """ Counts final images in the target folders to verify. """
    print("\n--- FINAL VERIFICATION ---")
    for split_name in ["train", "val", "test"]:
        for category in ["Healthy", "Diseased"]:
            path = os.path.join(TARGET_PATH, split_name, category)
            if os.path.exists(path):
                count = len([f for f in os.listdir(path) if f.lower().endswith(VALID_EXTENSIONS)])
                print(f"Confirmed in {split_name}/{category}: {count} images")


if __name__ == "__main__":
    create_binary_dataset()
    verify_dataset()
