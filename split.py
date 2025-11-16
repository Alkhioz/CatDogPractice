import os
import random
import shutil
from pathlib import Path

# Base config
BASE_DIR = Path("data")
TRAIN_DIR = BASE_DIR / "train"
VAL_DIR = BASE_DIR / "val"
TRAIN_RATIO = 0.8  # 80% train, 20% val

# Optional: fix seed for reproducibility
random.seed(42)

def main():
    if not TRAIN_DIR.exists():
        raise SystemExit(f"Train dir not found: {TRAIN_DIR}")

    for class_dir in TRAIN_DIR.iterdir():
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name
        print(f"Processing class: {class_name}")

        # All files in data/train/<class>/
        images = [p for p in class_dir.iterdir() if p.is_file()]
        if not images:
            print(f"  No images found in {class_dir}, skipping.")
            continue

        random.shuffle(images)
        split_index = int(len(images) * TRAIN_RATIO)
        train_imgs = images[:split_index]
        val_imgs = images[split_index:]

        print(f"  Total: {len(images)}, train: {len(train_imgs)}, val: {len(val_imgs)}")

        # Ensure val/<class>/ exists
        target_val_dir = VAL_DIR / class_name
        target_val_dir.mkdir(parents=True, exist_ok=True)

        # Move the 20% to val
        for img in val_imgs:
            dest = target_val_dir / img.name
            print(f"    Moving {img} -> {dest}")
            shutil.move(str(img), dest)

    print("Done.")

if __name__ == "__main__":
    main()

