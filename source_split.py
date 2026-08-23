import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DATASET_DIR = str(PROJECT_ROOT / "original dataset")
SPLIT_MANIFEST_NAME = "split_manifest.json"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IGNORE_FOLDERS = {"train", "val", "test", "removed_images", "graphs"}
DESTINATION_DATASET_DIRECTORY = str(PROJECT_ROOT / "dataset")
DESTINATION_DATASET_DIR = DESTINATION_DATASET_DIRECTORY


def resolve_source_dir(source_dir=None):
    if source_dir is None:
        return PROJECT_ROOT / "original dataset"
    source_path = Path(source_dir)
    return source_path if source_path.is_absolute() else (PROJECT_ROOT / source_path)


def iter_source_images(source_dir):
    source_root = resolve_source_dir(source_dir)
    if not source_root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {source_root}")
    for class_dir in sorted(source_root.iterdir()):
        if not class_dir.is_dir() or class_dir.name.lower() in IGNORE_FOLDERS:
            continue
        for image_file in sorted(class_dir.iterdir()):
            if image_file.is_file() and image_file.suffix.lower() in VALID_EXTENSIONS:
                yield class_dir.name, image_file.name

def _assign_split(rel_path, test_ratio=0.10, val_ratio=0.10):
    digest = hashlib.sha256(rel_path.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / float(0xFFFFFFFF)
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"

def build_split_manifest(source_dir, test_ratio=0.10, val_ratio=0.10):
    manifest = {}
    for class_name, image_name in iter_source_images(source_dir):
        rel_path = f"{class_name}/{image_name}"
        manifest[rel_path] = _assign_split(rel_path, test_ratio=test_ratio, val_ratio=val_ratio)
    return manifest

def ensure_source_split(source_dir=None, test_ratio=0.10, val_ratio=0.10):
    source_root = resolve_source_dir(source_dir)
    manifest_path = source_root / SPLIT_MANIFEST_NAME

    all_images = {f"{class_name}/{image_name}": class_name for class_name, image_name in iter_source_images(source_root)}

    if manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if isinstance(payload, dict) and "images" in payload:
                images = payload["images"]
                if isinstance(images, dict) and set(images) == set(all_images):
                    return images
        except (json.JSONDecodeError, OSError):
            pass

    manifest = build_split_manifest(source_dir, test_ratio=test_ratio, val_ratio=val_ratio)
    summary = {"train": sum(1 for split in manifest.values() if split == "train"),
               "val": sum(1 for split in manifest.values() if split == "val"),
               "test": sum(1 for split in manifest.values() if split == "test")}

    payload = {
        "images": manifest,
        "summary": summary,
        "ratios": {"train": 1.0 - test_ratio - val_ratio, "val": val_ratio, "test": test_ratio},
    }

    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)

    return manifest

def load_split_manifest(source_dir):
    source_root = Path(source_dir)
    manifest_path = source_root / SPLIT_MANIFEST_NAME
    if not manifest_path.exists():
        return ensure_source_split(source_dir)

    with manifest_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if isinstance(payload, dict) and "images" in payload:
        return payload["images"]
    raise ValueError(f"Invalid split manifest in {manifest_path}")
