import os
import shutil
import random
from tqdm import tqdm

SOURCE_DIR = "dataset/inr_currency_dataset/data"
DEST_DIR = "trained_model/dataset_split"

TRAIN_RATIO = 0.80   # 80% train
VAL_RATIO   = 0.10   # 10% val
TEST_RATIO  = 0.10   # 10% test

random.seed(42)

# Create folders
for split in ["train", "val", "test"]:
    for cls in os.listdir(SOURCE_DIR):
        os.makedirs(os.path.join(DEST_DIR, split, cls), exist_ok=True)

# Split and copy
for cls in os.listdir(SOURCE_DIR):
    cls_path = os.path.join(SOURCE_DIR, cls)
    images = [f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f))]
    random.shuffle(images)

    n = len(images)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    splits = {
        "train": images[:n_train],
        "val":   images[n_train:n_train + n_val],
        "test":  images[n_train + n_val:]
    }

    print(f"Class: {cls} → train:{len(splits['train'])} val:{len(splits['val'])} test:{len(splits['test'])}")

    for split_name, split_images in splits.items():
        for img in tqdm(split_images, desc=f"{cls}/{split_name}"):
            shutil.copy2(
                os.path.join(cls_path, img),
                os.path.join(DEST_DIR, split_name, cls, img)
            )

print("✅ Done! Dataset split complete.")
