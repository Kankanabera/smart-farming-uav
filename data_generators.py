import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def create_data_generators(dataset_dir):
    """
    Creates ImageDataGenerators for training, validation, and testing.
    
    Args:
        dataset_dir (str): Path to the root dataset directory containing 
                           'train', 'val', and 'test' subdirectories.
                           
    Returns:
        tuple: (train_generator, val_generator, test_generator)
    """
    
    # Define paths for train, validation, and test sets
    train_dir = os.path.join(dataset_dir, 'train')
    val_dir = os.path.join(dataset_dir, 'val')
    test_dir = os.path.join(dataset_dir, 'test')
    
    # Verify that the primary directories exist
    if not (os.path.exists(train_dir) and os.path.exists(val_dir) and os.path.exists(test_dir)):
        raise FileNotFoundError(f"Ensure that 'train', 'val', and 'test' folders exist in {dataset_dir}")
    
    # Hyperparameters as per requirements
    TARGET_SIZE = (224, 224)
    BATCH_SIZE = 16
    CLASS_MODE = 'categorical'

    # 1. Training ImageDataGenerator with Data Augmentation
    # Augmentation helps prevent overfitting by artificially expanding the training dataset
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        shear_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # 2. Validation and Testing ImageDataGenerator (No Augmentation)
    # We only apply rescaling for evaluation datasets
    eval_datagen = ImageDataGenerator(preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input)

    # 3. Create flow_from_directory for each split
    print("-" * 50)
    print("Setting up Training Data Generator:")
    train_generator = train_datagen.flow_from_directory(
        directory=train_dir,
        target_size=TARGET_SIZE,
        batch_size=BATCH_SIZE,
        class_mode=CLASS_MODE,
        shuffle=True               # Shuffle training data to improve learning robustly
    )

    print("\nSetting up Validation Data Generator:")
    val_generator = eval_datagen.flow_from_directory(
        directory=val_dir,
        target_size=TARGET_SIZE,
        batch_size=BATCH_SIZE,
        class_mode=CLASS_MODE,
        shuffle=False              # Keep validation order stable for reliable metrics
    )

    print("\nSetting up Testing Data Generator:")
    test_generator = eval_datagen.flow_from_directory(
        directory=test_dir,
        target_size=TARGET_SIZE,
        batch_size=BATCH_SIZE,
        class_mode=CLASS_MODE,
        shuffle=False              # Keep test data sequentially sorted for reliable evaluation
    )
    print("-" * 50)

    # 4. Extract and print class info
    # 'class_indices' creates a dictionary mapping original class folder names to integer indices
    class_indices = train_generator.class_indices
    num_classes = len(class_indices)

    print("\n[INFO] Dataset Overview:")
    print(f"Total number of target classes: {num_classes}")
    print("Class Indices Mapping:")
    
    # Sort the dictionary keys to ensure deterministic printing
    for class_name in sorted(class_indices.keys()):
        print(f"  - {class_name}: {class_indices[class_name]}")
    print("-" * 50)

    return train_generator, val_generator, test_generator

if __name__ == "__main__":
    import sys
    
    # Accept dataset directory from context or prompt the user directly via terminal
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    else:
        dataset_path = input("Enter the path to your dataset root folder: ").strip()
        
    if dataset_path and os.path.exists(dataset_path):
        try:
            train_gen, val_gen, test_gen = create_data_generators(dataset_path)
            print("Data generators successfully initialized!")
        except Exception as e:
            print(f"Detailed Error: {e}")
    else:
        print("Error: Invalid or missing dataset path.")
