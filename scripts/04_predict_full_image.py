import os
import numpy as np
import torch
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

from unet_model import UNet


image_path = "data/image/S2_2022_features.tif"
model_path = "models/best_unet_finetune_2020.pth"
out_path = "results/unet_segmentation_2022.tif"

num_classes = 5
in_channels = 10
patch_size = 256
stride = 128

os.makedirs("results", exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = UNet(in_channels=in_channels, num_classes=num_classes).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

with rasterio.open(image_path) as src:
    profile = src.profile.copy()
    height = src.height
    width = src.width

    profile.update(
        count=1,
        dtype=rasterio.uint8,
        nodata=255
    )

    prediction_sum = np.zeros((num_classes, height, width), dtype=np.float32)
    count_map = np.zeros((height, width), dtype=np.float32)

    for y in tqdm(range(0, height - patch_size + 1, stride)):
        for x in range(0, width - patch_size + 1, stride):
            window = Window(x, y, patch_size, patch_size)
            img = src.read(window=window).astype(np.float32)

            if img.max() > 10:
                img = img / 10000.0

            img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)

            tensor = torch.from_numpy(img).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(tensor)
                prob = torch.softmax(output, dim=1).cpu().numpy()[0]

            prediction_sum[:, y:y+patch_size, x:x+patch_size] += prob
            count_map[y:y+patch_size, x:x+patch_size] += 1

    count_map[count_map == 0] = 1
    prediction_sum = prediction_sum / count_map

    final_pred = np.argmax(prediction_sum, axis=0).astype(np.uint8)

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(final_pred, 1)

print("Prediction saved:", out_path)