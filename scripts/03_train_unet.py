import os
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from unet_model import UNet


# =========================
# 1. 基本参数
# =========================

NUM_CLASSES = 5          # 真实类别：0,1,2,3,4
IN_CHANNELS = 10         # 如果你是 10 波段 features，就用 10；如果只有 6 波段，改成 6
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 1e-4
IGNORE_INDEX = 255       # 未标注区域，不参与训练和评价


# =========================
# 2. 数据集读取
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

        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        img = np.load(img_path).astype(np.float32)       # C, H, W
        mask = np.load(mask_path).astype(np.int64)       # H, W

        # 把 ArcGIS / GeoTIFF 可能产生的 NoData 值 65535 统一改成 255
        mask[mask == 65535] = IGNORE_INDEX

        # 只允许 0,1,2,3,4,255 这些值
        valid_values = [0, 1, 2, 3, 4, IGNORE_INDEX]
        mask[~np.isin(mask, valid_values)] = IGNORE_INDEX

        # Sentinel-2 反射率如果是 0-10000，需要归一化到 0-1
        # 如果你的数据已经是 0-1，这一步不会造成明显影响
        if np.nanmax(img) > 10:
            img = img / 10000.0

        # 处理 NaN 和无穷值
        img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)

        img = torch.from_numpy(img).float()
        mask = torch.from_numpy(mask).long()

        return img, mask


# =========================
# 3. IoU 计算，忽略 255
# =========================

def compute_iou(pred, target, num_classes, ignore_index=255):
    """
    pred:   H, W 或 N, H, W
    target: H, W 或 N, H, W
    """
    ious = []

    pred = pred.reshape(-1)
    target = target.reshape(-1)

    # 忽略未标注区域
    valid_mask = target != ignore_index
    pred = pred[valid_mask]
    target = target[valid_mask]

    # 如果这个 batch 没有任何有效标签
    if target.numel() == 0:
        return [float("nan")] * num_classes

    for cls in range(num_classes):
        pred_inds = pred == cls
        target_inds = target == cls

        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()

        if union == 0:
            ious.append(float("nan"))
        else:
            ious.append(intersection / union)

    return ious


# =========================
# 4. 训练主函数
# =========================

def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    train_img_dir = "dataset/train/images"
    train_mask_dir = "dataset/train/masks"
    val_img_dir = "dataset/val/images"
    val_mask_dir = "dataset/val/masks"

    train_dataset = RemoteSensingDataset(train_img_dir, train_mask_dir)
    val_dataset = RemoteSensingDataset(val_img_dir, val_mask_dir)

    print("Train samples:", len(train_dataset))
    print("Val samples:", len(val_dataset))

    if len(train_dataset) == 0:
        raise ValueError("训练集为空，请检查 dataset/train/images 是否有 .npy 文件。")

    if len(val_dataset) == 0:
        raise ValueError("验证集为空，请检查 dataset/val/images 是否有 .npy 文件。")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = UNet(
        in_channels=IN_CHANNELS,
        num_classes=NUM_CLASSES
    ).to(device)

    # 关键：忽略 255
    class_weights = torch.tensor(
        [1.0, 2.0, 3.0, 3.0, 2.5],
        dtype=torch.float32
        ).to(device)
    
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        ignore_index=IGNORE_INDEX
        )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    os.makedirs("models", exist_ok=True)

    best_miou = -1.0

    for epoch in range(EPOCHS):
        # =========================
        # 训练阶段
        # =========================
        model.train()
        train_loss = 0.0
        valid_train_batches = 0

        train_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}",
            leave=True
        )

        for imgs, masks in train_bar:
            imgs = imgs.to(device)
            masks = masks.to(device)

            # 如果整个 batch 都是 255，没有有效标签，跳过
            if torch.all(masks == IGNORE_INDEX):
                continue

            outputs = model(imgs)
            loss = criterion(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            valid_train_batches += 1

            train_bar.set_postfix(loss=loss.item())

        if valid_train_batches > 0:
            train_loss = train_loss / valid_train_batches
        else:
            train_loss = float("nan")

        # =========================
        # 验证阶段
        # =========================
        model.eval()
        val_loss = 0.0
        valid_val_batches = 0
        all_ious = []

        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)

                # 如果整个 batch 都是 255，跳过
                if torch.all(masks == IGNORE_INDEX):
                    continue

                outputs = model(imgs)
                loss = criterion(outputs, masks)

                val_loss += loss.item()
                valid_val_batches += 1

                preds = torch.argmax(outputs, dim=1)

                ious = compute_iou(
                    preds.cpu(),
                    masks.cpu(),
                    NUM_CLASSES,
                    ignore_index=IGNORE_INDEX
                )
                all_ious.append(ious)

        if valid_val_batches > 0:
            val_loss = val_loss / valid_val_batches
        else:
            val_loss = float("nan")

        if len(all_ious) > 0:
            all_ious = np.array(all_ious, dtype=np.float32)
            mean_iou_per_class = np.nanmean(all_ious, axis=0)
            miou = np.nanmean(mean_iou_per_class)
        else:
            mean_iou_per_class = np.array([float("nan")] * NUM_CLASSES)
            miou = float("nan")

        print(
            f"Epoch {epoch + 1}: "
            f"Train Loss={train_loss:.4f}, "
            f"Val Loss={val_loss:.4f}, "
            f"mIoU={miou:.4f}"
        )
        print("IoU per class:", mean_iou_per_class)

        # =========================
        # 保存最佳模型
        # =========================
        if not np.isnan(miou) and miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), "models/best_unet.pth")
            print("Saved best model.")

    print("Training finished. Best mIoU:", best_miou)


if __name__ == "__main__":
    train()