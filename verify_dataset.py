import os

def verify_dataset(dataset_path, imbalance_threshold=10, reliability_threshold=50):
    """
    Verifies the image dataset for multi-class classification.
    Expects dataset_path to contain 'train', 'val', and 'test' folders.
    """
    splits = ['train', 'val', 'test']
    
    # Check if dataset path exists
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset path '{dataset_path}' does not exist.")
        return

    split_paths = [os.path.join(dataset_path, split) for split in splits]
    if not any(os.path.isdir(path) for path in split_paths):
        raw_classes = sorted(
            d for d in os.listdir(dataset_path)
            if os.path.isdir(os.path.join(dataset_path, d))
        )
        print("=" * 65)
        print(" RAW DATASET VERIFICATION REPORT")
        print("=" * 65)
        print(f"Total number of classes found: {len(raw_classes)}\n")
        for cls in raw_classes:
            count = sum(
                1 for name in os.listdir(os.path.join(dataset_path, cls))
                if os.path.isfile(os.path.join(dataset_path, cls, name))
            )
            risk = " [!] val/test reliability risk after splitting" if count < reliability_threshold else ""
            print(f"{cls}: {count} images{risk}")
        print(f"\nReliability threshold: {reliability_threshold} images per class")
        return

    # Check for required splits
    for split in splits:
        split_path = os.path.join(dataset_path, split)
        if not os.path.exists(split_path):
            print(f"Warning: Split folder '{split}' missing in '{dataset_path}'.")

    # Gather class information
    class_stats = {}
    all_classes = set()
    empty_folders = []

    for split in splits:
        split_path = os.path.join(dataset_path, split)
        if os.path.exists(split_path):
            classes = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
            all_classes.update(classes)
            
            for cls in classes:
                cls_path = os.path.join(split_path, cls)
                # Count files (assuming all files in these folders are images)
                files = [f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f))]
                num_images = len(files)
                
                if num_images == 0:
                    empty_folders.append(os.path.join(split, cls))
                
                if cls not in class_stats:
                    class_stats[cls] = {'train': 0, 'val': 0, 'test': 0}
                
                class_stats[cls][split] = num_images

    # 1. Total number of classes
    print("=" * 65)
    print(" DATASET VERIFICATION REPORT")
    print("=" * 65)
    print(f"Total number of unique classes found: {len(all_classes)}\n")

    if len(all_classes) == 0:
        print("No classes found. Please check your dataset path and structure.")
        return

    # 2. Number of images per class in train, val, test
    print(f"{'Class Name':<25} | {'Train':<8} | {'Val':<8} | {'Test':<8} | {'Total':<8}")
    print("-" * 65)
    
    for cls in sorted(all_classes):
        stats = class_stats.get(cls, {'train': 0, 'val': 0, 'test': 0})
        train_cnt = stats['train']
        val_cnt = stats['val']
        test_cnt = stats['test']
        total = train_cnt + val_cnt + test_cnt
        print(f"{cls:<25} | {train_cnt:<8} | {val_cnt:<8} | {test_cnt:<8} | {total:<8}")
    print("-" * 65)
    print()

    reliability_risks = [
        (cls, class_stats[cls]['val'], class_stats[cls]['test'])
        for cls in sorted(all_classes)
        if class_stats[cls]['val'] < reliability_threshold
        or class_stats[cls]['test'] < reliability_threshold
    ]
    if reliability_risks:
        print(f"[!] VAL/TEST RELIABILITY RISK (under {reliability_threshold} images):")
        for cls, val_count, test_count in reliability_risks:
            print(f"  - {cls}: val={val_count}, test={test_count}")
        print()

    # 3. Detect empty folders
    if empty_folders:
        print("[!] EMPTY FOLDERS DETECTED:")
        for folder in empty_folders:
            print(f"  - {folder}")
        print()
    else:
        print("[*] No empty folders detected.\n")

    # 4. Show class imbalance (highlight classes with very low images)
    print("[*] CLASS IMBALANCE ANALYSIS:")
    # Check the train split for imbalance as it's the most critical for training
    train_counts = [class_stats[cls]['train'] for cls in all_classes if cls in class_stats]
    
    if train_counts:
        avg_train = sum(train_counts) / len(train_counts)
        print(f"  Average images per class in 'train': {avg_train:.1f}")
        
        imbalanced_classes = []
        for cls in sorted(all_classes):
            train_cnt = class_stats.get(cls, {}).get('train', 0)
            # Flag if train count is less than the threshold or significantly lower than average (e.g., < 50% of avg)
            if train_cnt < imbalance_threshold or train_cnt < (avg_train * 0.5):
                imbalanced_classes.append((cls, train_cnt))
                
        if imbalanced_classes:
            print("  [!] Warning: The following classes have very low image counts in 'train' split:")
            for cls, count in imbalanced_classes:
                tag = "CRITICALLY LOW" if count < imbalance_threshold else "BELOW AVERAGE"
                print(f"  - {cls}: {count} images ({tag})")
        else:
            print("  Dataset appears reasonably balanced (no classes with critically low counts).")
    else:
        print("  Could not analyze imbalance (no training data found).")

    print("\n" + "=" * 65)

if __name__ == "__main__":
    import sys
    
    # You can pass the dataset directory as a command line argument,
    # or it will prompt you for the path.
    if len(sys.argv) > 1:
        dataset_dir = sys.argv[1]
    else:
        dataset_dir = input("Enter the path to your dataset folder: ").strip()
        
    if dataset_dir:
        # You can adjust the imbalance_threshold as needed
        verify_dataset(dataset_dir, imbalance_threshold=10)
    else:
        print("No dataset path provided.")
