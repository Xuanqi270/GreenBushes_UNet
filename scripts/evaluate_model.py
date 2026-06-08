import os
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader

from unet_model import UNet


# =========================
# 1. 参数设置
# =========================

NUM_CLASSES = 5
IN_CHANNELS = 10
IGNORE_INDEX = 255
BATCH_SIZE = 4

# 评估 2025 主模型
MODEL_PATH = "models/best_unet_finetune_2020.pth"
IMG_DIR = "dataset_2020/val/images"
MASK_DIR = "dataset_2020/val/masks"
OUT_CSV = "results/tables/evaluation_2020_finetune_val.csv"

# 如果你要评估 2020 微调模型，把上面几行改成：
# MODEL_PATH = "models/best_unet_finetune_2020.pth"
# IMG_DIR = "dataset_2020/val/images"
# MASK_DIR = "dataset_2020/val/masks"
# OUT_CSV = "results/tables/evaluation_2020_finetune_val.csv"


CLASS_NAMES = {
    0: "Natural Background",
    1: "Open Pit",
    2: "Processing Plant",
    3: "Tailings Storage",
    4: "Waste Dump"
}


# =========================
# 2. Dataset
# =========================

class RemoteSensingDataset(Dataset):
    def __init__(self, img_dir, mask_dir):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.files = sorted([
            f for f in os.listdir(img_dir)
            if f.endswith(".npy")
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_name = self.files[idx]
        mask_name = img_name.replace("img_", "mask_")

        img = np.load(os.path.join(self.img_dir, img_name)).astype(np.float32)
        mask = np.load(os.path.join(self.mask_dir, mask_name)).astype(np.int64)

        mask[mask == 65535] = IGNORE_INDEX
        mask[~np.isin(mask, [0, 1, 2, 3, 4, IGNORE_INDEX])] = IGNORE_INDEX

        if np.nanmax(img) > 10:
            img = img / 10000.0

        img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)

        return torch.from_numpy(img).float(), torch.from_numpy(mask).long()


# =========================
# 3. 评价函数
# =========================

def update_confusion_matrix(conf_mat, pred, target, num_classes, ignore_index=255):
    pred = pred.reshape(-1)
    target = target.reshape(-1)

    valid = target != ignore_index
    pred = pred[valid]
    target = target[valid]

    for t, p in zip(target, pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            conf_mat[t, p] += 1

    return conf_mat


def compute_metrics(conf_mat):
    records = []

    total_correct = np.trace(conf_mat)
    total_pixels = conf_mat.sum()
    oa = total_correct / total_pixels if total_pixels > 0 else np.nan

    ious = []
    f1s = []

    for cls in range(conf_mat.shape[0]):
        tp = conf_mat[cls, cls]
        fp = conf_mat[:, cls].sum() - tp
        fn = conf_mat[cls, :].sum() - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else np.nan
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else np.nan

        ious.append(iou)
        f1s.append(f1)

        records.append({
            "class_id": cls,
            "class_name": CLASS_NAMES[cls],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "support_pixels": int(conf_mat[cls, :].sum())
        })

    miou = np.nanmean(ious)
    mf1 = np.nanmean(f1s)

    return records, oa, miou, mf1


# =========================
# 4. 主程序
# =========================

def main():
    os.makedirs("results/tables", exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    dataset = RemoteSensingDataset(IMG_DIR, MASK_DIR)
    print("Evaluation samples:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = UNet(
        in_channels=IN_CHANNELS,
        num_classes=NUM_CLASSES
    ).to(device)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    with torch.no_grad():
        for imgs, masks in tqdm(loader, desc="Evaluating"):
            imgs = imgs.to(device)
            masks = masks.to(device)

            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)

            conf_mat = update_confusion_matrix(
                conf_mat,
                preds.cpu().numpy(),
                masks.cpu().numpy(),
                NUM_CLASSES,
                IGNORE_INDEX
            )

    records, oa, miou, mf1 = compute_metrics(conf_mat)

    df = pd.DataFrame(records)

    summary = pd.DataFrame([{
        "class_id": "mean",
        "class_name": "Mean / Overall",
        "precision": np.nan,
        "recall": np.nan,
        "f1": mf1,
        "iou": miou,
        "support_pixels": int(conf_mat.sum())
    }])

    df_out = pd.concat([df, summary], ignore_index=True)
    df_out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("Confusion matrix:")
    print(conf_mat)
    print()
    print(df_out)
    print()
    print(f"Overall Accuracy: {oa:.4f}")
    print(f"Mean IoU: {miou:.4f}")
    print(f"Mean F1: {mf1:.4f}")
    print("Saved:", OUT_CSV)


if __name__ == "__main__":
    main()