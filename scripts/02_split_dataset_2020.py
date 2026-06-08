import os
import random
import shutil


img_dir = "patches_2020/images"
mask_dir = "patches_2020/masks"

out_root = "dataset_2020"

splits = ["train", "val", "test"]

for split in splits:
    os.makedirs(os.path.join(out_root, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_root, split, "masks"), exist_ok=True)

files = sorted([f for f in os.listdir(img_dir) if f.endswith(".npy")])

random.seed(42)
random.shuffle(files)

n = len(files)
n_train = int(n * 0.7)
n_val = int(n * 0.15)

train_files = files[:n_train]
val_files = files[n_train:n_train + n_val]
test_files = files[n_train + n_val:]

split_dict = {
    "train": train_files,
    "val": val_files,
    "test": test_files
}

for split, split_files in split_dict.items():
    for f in split_files:
        img_src = os.path.join(img_dir, f)
        mask_src = os.path.join(mask_dir, f.replace("img_", "mask_"))

        img_dst = os.path.join(out_root, split, "images", f)
        mask_dst = os.path.join(out_root, split, "masks", f.replace("img_", "mask_"))

        shutil.copy(img_src, img_dst)
        shutil.copy(mask_src, mask_dst)

print("2020 fine-tune dataset split finished.")
print(f"Train: {len(train_files)}")
print(f"Val: {len(val_files)}")
print(f"Test: {len(test_files)}")