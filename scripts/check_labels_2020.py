import os
import numpy as np

mask_dir = "dataset_2020/train/masks"

values = set()

for f in os.listdir(mask_dir):
    if f.endswith(".npy"):
        mask = np.load(os.path.join(mask_dir, f))
        values.update(np.unique(mask).tolist())

print("Unique label values:", sorted(values))