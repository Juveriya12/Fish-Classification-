"""
src/data_preprocessing.py
Loads train/val/test ImageDataGenerators from an already split dataset.
Generates class_indices.json for consistent class ordering.
"""

import json
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# CONFIG
DATA_DIR = Path("data")             # your root dataset folder
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_INDICES_PATH = DATA_DIR / "class_indices.json"

def get_generators():
    """
    Returns train_gen, val_gen, test_gen using ImageDataGenerator.
    Saves class indices JSON for reference.
    """
    # Augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1.0/255.0,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest"
    )

    # No augmentation for validation/test
    test_datagen = ImageDataGenerator(rescale=1.0/255.0)

    # Create generators
    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=True
    )
    val_gen = test_datagen.flow_from_directory(
        VAL_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=False
    )
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", shuffle=False
    )

    # Save class indices (mapping class name → index)
    classes_sorted = sorted(train_gen.class_indices, key=lambda x: train_gen.class_indices[x])
    with open(CLASS_INDICES_PATH, "w") as f:
        json.dump(classes_sorted, f, indent=2)
    print(f"Saved class list to {CLASS_INDICES_PATH}")

    return train_gen, val_gen, test_gen


if __name__ == "__main__":
    tg, vg, teg = get_generators()
    print("Train samples:", tg.samples)
    print("Val samples:", vg.samples)
    print("Test samples:", teg.samples)
