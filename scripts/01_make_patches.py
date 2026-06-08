import os
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

image_path = r"data/image/S2_2025_features.tif"
label_path = r"data/label/label_2025.tif"

out_img_dir = r"patches/images"
out_mask_dir = r"patches/masks"

os.makedirs(out_img_dir, exist_ok=True)
os.makedirs(out_mask_dir, exist_ok=True)

patch_size = 128
stride = 32

with rasterio.open(image_path) as src_img, rasterio.open(label_path) as src_mask:
    width = src_img.width
    height = src_img.height

    assert src_img.width == src_mask.width
    assert src_img.height == src_mask.height

    patch_id = 0

    for y in tqdm(range(0, height - patch_size + 1, stride)):
        for x in range(0, width - patch_size + 1, stride):
            window = Window(x, y, patch_size, patch_size)

            img_patch = src_img.read(window=window)      # shape: C, H, W
            mask_patch = src_mask.read(1, window=window) # shape: H, W
            
            mask_patch = mask_patch.astype(np.int64)
            # 把 ArcGIS/GeoTIFF 的 NoData 值统一改成 255
            mask_patch[mask_patch == 65535] = 255
            # 防止其他异常值进入训练
            mask_patch[~np.isin(mask_patch, [0, 1, 2, 3, 4, 255])] = 255

            # 跳过完全没有标签的区域
            # 如果你的自然背景也是 0，这里不要用全 0 跳过
            # 可以根据 nodata 判断
            valid_ratio = np.mean(mask_patch != 255)
            
            if valid_ratio < 0.01:
                continue

            # 跳过无效值太多的 patch
            if np.isnan(img_patch).any():
                continue

            np.save(os.path.join(out_img_dir, f"img_{patch_id:05d}.npy"), img_patch)
            np.save(os.path.join(out_mask_dir, f"mask_{patch_id:05d}.npy"), mask_patch)

            patch_id += 1

print(f"Finished. Total patches: {patch_id}")