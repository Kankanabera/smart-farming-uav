import json
import os
from pathlib import Path
from source_split import ensure_source_split, load_split_manifest, SOURCE_DATASET_DIR

def test_source_split_has_one_assignment_per_image():
    manifest = ensure_source_split(SOURCE_DATASET_DIR)
    assert manifest, 'split manifest should not be empty'

    assignments = load_split_manifest(SOURCE_DATASET_DIR)
    assert isinstance(assignments, dict)

    seen = {}
    for rel_path, split in assignments.items():
        assert split in {'train', 'val', 'test'}, f'Invalid split: {split}'
        assert rel_path not in seen, f'Duplicate image assignment for {rel_path}'
        seen[rel_path] = split

    source_root = Path(SOURCE_DATASET_DIR)
    all_images = []
    for class_dir in sorted(source_root.iterdir()):
        if not class_dir.is_dir() or class_dir.name.lower() in {'train', 'val', 'test', 'removed_images', 'graphs'}:
            continue
        for image in class_dir.iterdir():
            if image.is_file() and image.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
                all_images.append(f'{class_dir.name}/{image.name}')

    assert set(assignments) == set(all_images), 'manifest must cover every source image exactly once'
    assert len(assignments) == len(all_images), 'every image must be assigned once'

    manifest_path = Path(SOURCE_DATASET_DIR) / 'split_manifest.json'
    assert manifest_path.exists(), 'split manifest should be saved to source dataset root'

    with manifest_path.open('r', encoding='utf-8') as fh:
        payload = json.load(fh)
    assert 'images' in payload and 'summary' in payload
