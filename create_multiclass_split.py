import os
import shutil
from pathlib import Path
from PIL import Image

from source_split import DESTINATION_DATASET_DIRECTORY, ensure_source_split

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_PATH = str(PROJECT_ROOT / "original dataset")
SKIP_FOLDERS = {"train", "val", "test", "removed_images", "graphs"}
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")


def create_multiclass_split():
    """
    Creates train, val, and test splits in DESTINATION_DATASET_DIRECTORY
    using the deterministic SHA-256 manifest from source_split.py.
    """
    manifest = ensure_source_split(SOURCE_PATH, test_ratio=0.10, val_ratio=0.10)

    count_by_split = {"train": {}, "val": {}, "test": {}}

    print("--- Creating Multi-Class Dataset Splits ---")
    print(f"Source: {SOURCE_PATH}\n")

    for folder_name in sorted(os.listdir(SOURCE_PATH)):
        folder_path = os.path.join(SOURCE_PATH, folder_name)
        if not os.path.isdir(folder_path) or folder_name in SKIP_FOLDERS:
            continue

        print(f"Processing Class: {folder_name}")

        for img_name in sorted(os.listdir(folder_path)):
            if not img_name.lower().endswith(VALID_EXTENSIONS):
                continue

            rel_path = f"{folder_name}/{img_name}"
            split_name = manifest.get(rel_path)
            if not split_name:
                continue

            src_img_path = os.path.join(folder_path, img_name)
            target_dir = Path(DESTINATION_DATASET_DIRECTORY) / split_name / folder_name
            target_dir.mkdir(parents=True, exist_ok=True)
            dest_img_path = target_dir / img_name

            try:
                with Image.open(src_img_path) as img:
                    img.verify()
                shutil.copy2(src_img_path, dest_img_path)
                count_by_split[split_name][folder_name] = count_by_split[split_name].get(folder_name, 0) + 1
            except Exception as e:
                print(f"   [Error] Skipping corrupted file: {img_name} ({e})")

    print("\n" + "=" * 65)
    print(" MULTI-CLASS DATASET SPLIT COMPLETE")
    print("=" * 65)
    for split_name in ["train", "val", "test"]:
        total_split = sum(count_by_split[split_name].values())
        print(f"\n[{split_name.upper()} SPLIT — Total: {total_split} images]")
        for cls, count in sorted(count_by_split[split_name].items()):
            print(f"  - {cls:<25}: {count} images")
    print("=" * 65)


if __name__ == "__main__":
    create_multiclass_split()
