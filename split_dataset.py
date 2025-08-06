from sklearn.model_selection import train_test_split
import os
import shutil

DATASET_DIR = r"C:\Bhavya\Internships\Files\garbage_classification"
OUTPUT_DIR = "data_split"
SPLIT_RATIO = 0.2  # 20% validation

os.makedirs(os.path.join(OUTPUT_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "val"), exist_ok=True)

# Explicitly specify the class folders you want
classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

for cls in classes:
    class_dir = os.path.join(DATASET_DIR, cls)
    # Only get actual files
    images = [f for f in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, f))]

    train_imgs, val_imgs = train_test_split(images, test_size=SPLIT_RATIO, random_state=42)

    train_class_dir = os.path.join(OUTPUT_DIR, "train", cls)
    val_class_dir = os.path.join(OUTPUT_DIR, "val", cls)

    os.makedirs(train_class_dir, exist_ok=True)
    os.makedirs(val_class_dir, exist_ok=True)

    for img in train_imgs:
        shutil.copy(os.path.join(class_dir, img), os.path.join(train_class_dir, img))

    for img in val_imgs:
        shutil.copy(os.path.join(class_dir, img), os.path.join(val_class_dir, img))

print("✅ Dataset split completed.")
