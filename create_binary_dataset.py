import os
import shutil
import uuid
from PIL import Image

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
SOURCE_PATH = "C:/Desktop/minor project/dataset"
TARGET_PATH = "C:/Desktop/minor project/dataset_binary"

# Folders to explicitly skip (Case-Sensitive as requested)
SKIP_FOLDERS = ["train", "val", "test", "removed_images", "graphs"]
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")

def create_binary_dataset():
    """
    Copies images from the multi-class dataset into a new Binary structure:
    Healthy/ vs Diseased/
    """
    
    # 1. Initialize counters
    count_healthy = 0
    count_diseased = 0
    
    # 2. Create target directories if they don't exist
    healthy_dir = os.path.join(TARGET_PATH, "Healthy")
    diseased_dir = os.path.join(TARGET_PATH, "Diseased")
    
    os.makedirs(healthy_dir, exist_ok=True)
    os.makedirs(diseased_dir, exist_ok=True)
    
    print(f"--- Starting Binary Dataset Creation ---")
    print(f"Source: {SOURCE_PATH}")
    print(f"Target: {TARGET_PATH}\n")

    # 3. Iterate through source folders
    for folder_name in os.listdir(SOURCE_PATH):
        # Skip files, only process directories
        folder_path = os.path.join(SOURCE_PATH, folder_name)
        if not os.path.isdir(folder_path):
            continue
            
        # Skip specific non-image folders
        if folder_name in SKIP_FOLDERS:
            print(f"Skipping: {folder_name}")
            continue
            
        # Determine target category
        is_healthy = "healthy" in folder_name.lower()
        target_category_dir = healthy_dir if is_healthy else diseased_dir
        
        print(f"Processing: {folder_name} -> {'Healthy' if is_healthy else 'Diseased'}")

        # 4. Process images inside the folder
        for img_name in os.listdir(folder_path):
            if not img_name.lower().endswith(VALID_EXTENSIONS):
                continue
                
            src_img_path = os.path.join(folder_path, img_name)
            
            # Simple unique renaming to prevent conflicts (Prefix with class name)
            # Example: Apple_healthy_image1.jpg
            safe_name = f"{folder_name}_{img_name}"
            dest_img_path = os.path.join(target_category_dir, safe_name)

            # Check if file already exists in target (Double safety)
            if os.path.exists(dest_img_path):
                # Add a unique suffix if conflict occurs
                base, ext = os.path.splitext(safe_name)
                dest_img_path = os.path.join(target_category_dir, f"{base}_{uuid.uuid4().hex[:6]}{ext}")

            # 5. Copy the image safely
            try:
                # Optional: Open with PIL to verify it's not corrupted
                with Image.open(src_img_path) as img:
                    img.verify() # Verify it's a valid image file
                
                shutil.copy2(src_img_path, dest_img_path)
                
                if is_healthy:
                    count_healthy += 1
                else:
                    count_diseased += 1
            except Exception as e:
                print(f"   [Error] Skipping corrupted file: {img_name} ({e})")

    # 6. Final Summary
    print("\n" + "="*40)
    print("BINARY DATASET CREATION COMPLETE")
    print("="*40)
    print(f"Total images copied to Healthy:  {count_healthy}")
    print(f"Total images copied to Diseased: {count_diseased}")
    print(f"Total binary dataset size:       {count_healthy + count_diseased}")
    print("="*40)

def verify_dataset():
    """ Counts final images in the target folders to verify. """
    print("\n--- FINAL VERIFICATION ---")
    for category in ["Healthy", "Diseased"]:
        path = os.path.join(TARGET_PATH, category)
        if os.path.exists(path):
            count = len([f for f in os.listdir(path) if f.lower().endswith(VALID_EXTENSIONS)])
            print(f"Confirmed in {category}: {count} images")

if __name__ == "__main__":
    create_binary_dataset()
    verify_dataset()
