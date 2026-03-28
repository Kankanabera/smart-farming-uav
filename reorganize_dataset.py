import os
import shutil

def reorganize_dataset(dataset_dir):
    """
    Reorganizes the dataset from having 'Diseased' and 'Healthy' parent folders
    into a flat structure where all class folders reside directly within the main dataset folder.
    """
    subfolders_to_flatten = ["Diseased", "Healthy"]
    
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset directory '{dataset_dir}' does not exist.")
        return

    print(f"Starting reorganization in: {dataset_dir}")
    print("-" * 50)

    for subfolder_name in subfolders_to_flatten:
        subfolder_path = os.path.join(dataset_dir, subfolder_name)
        
        # Check if 'Diseased' or 'Healthy' folder actually exists
        if not os.path.isdir(subfolder_path):
            print(f"Skipping '{subfolder_name}': Folder not found in {dataset_dir}")
            continue
            
        print(f"\nScanning '{subfolder_name}' directory...")
        
        # List all class directories inside the subfolder
        for class_name in os.listdir(subfolder_path):
            class_path = os.path.join(subfolder_path, class_name)
            
            # Ensure we are only moving directories
            if not os.path.isdir(class_path):
                continue
                
            target_class_path = os.path.join(dataset_dir, class_name)
            
            # Check if the target folder already exists to prevent overwriting
            if os.path.exists(target_class_path):
                print(f"  [SKIPPED] Class '{class_name}' already exists in the main directory.")
                continue
                
            print(f"  [MOVED] Moving '{class_name}' -> main dataset directory")
            try:
                shutil.move(class_path, target_class_path)
            except Exception as e:
                print(f"  [ERROR] Failed to move '{class_name}': {e}")
                
        # After attempting to move all folders, check if the source subfolder is now empty
        if not os.listdir(subfolder_path):
            try:
                os.rmdir(subfolder_path)
                print(f"[CLEANUP] Removed empty directory: '{subfolder_name}'")
            except Exception as e:
                print(f"[ERROR] Could not remove '{subfolder_name}': {e}")
        else:
            print(f"[NOTE] '{subfolder_name}' was not removed because it still contains files/folders.")
            
    print("-" * 50)
    print("Dataset reorganization complete!")

if __name__ == "__main__":
    # Point this to your actual dataset directory path
    DATASET_PATH = "C:\\Desktop\\minor project\\dataset"
    reorganize_dataset(DATASET_PATH)
