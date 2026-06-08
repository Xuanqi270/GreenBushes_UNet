import os
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm


image_path = r"data/image/S2_2020_features.tif"
label_path = r"data/label/label_2020.tif"

out_img_dir = r"patches_2020/images"
out_mask_dir = r"patches_2020/masks"

os.makedirs(out_img_dir, exist_ok=True)
os.makedirs(out_mask_dir, exist_ok=True)

patch_size = 128
stride = 32

valid_classes = [0, 1, 2, 3, 4, 255]


with rasterio.open(image_path) as src_img, rasterio.open(label_path) as src_mask:
    assert src_img.width == src_mask.width, "影像和标签宽度不一致"
    assert src_img.height == src_mask.height, "影像和标签高度不一致"

    width = src_img.width
    height = src_img.height

    patch_id = 0

    for y in tqdm(range(0, height - patch_size + 1, stride)):
        for x in range(0, width - patch_size + 1, stride):
            window = Window(x, y, patch_size, patch_size)

            img_patch = src_img.read(window=window)
            mask_patch = src_mask.read(1, window=window)

            mask_patch = mask_patch.astype(np.int64)

            # 处理 ArcGIS NoData
            mask_patch[mask_patch == 65535] = 255
            mask_patch[~np.isin(mask_patch, valid_classes)] = 255

            # 有效标注比例
            valid_ratio = np.mean(mask_patch != 255)

            # 少量样本微调时，可以稍微放宽
            if valid_ratio < 0.005:
                continue

            if np.isnan(img_patch).any():
                continue

            np.save(
                os.path.join(out_img_dir, f"img_2020_{patch_id:05d}.npy"),
                img_patch
            )

            np.save(
                os.path.join(out_mask_dir, f"mask_2020_{patch_id:05d}.npy"),
                mask_patch
            )

            patch_id += 1

print(f"Finished. Total 2020 patches: {patch_id}")