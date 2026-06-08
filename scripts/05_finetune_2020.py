import os
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from unet_model import UNet


NUM_CLASSES = 5
IN_CHANNELS = 10
BATCH_SIZE = 4
EPOCHS = 15
LEARNING_RATE = 1e-5
IGNORE_INDEX = 255

PRETRAINED_MODEL = "models/best_unet.pth"
SAVE_MODEL = "models/best_unet_finetune_2020.pth"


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

        img = torch.from_numpy(img).float()
        mask = torch.from_numpy(mask).long()

        return img, mask


def compute_iou(pred, target, num_classes, ignore_index=255):
    ious = []

    pred = pred.reshape(-1)
    target = target.reshape(-1)

    valid_mask = target != ignore_index
    pred = pred[valid_mask]
    target = target[valid_mask]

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


def finetune():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    train_dataset = RemoteSensingDataset(
        "dataset_2020/train/images",
        "dataset_2020/train/masks"
    )

    val_dataset = RemoteSensingDataset(
        "dataset_2020/val/images",
        "dataset_2020/val/masks"
    )

    print("2020 fine-tune train samples:", len(train_dataset))
    print("2020 fine-tune val samples:", len(val_dataset))

    if len(train_dataset) == 0:
        raise ValueError("2020 训练集为空，请检查 dataset_2020/train/images。")

    if len(val_dataset) == 0:
        raise ValueError("2020 验证集为空，请检查 dataset_2020/val/images。")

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

    # 加载 2025 训练好的模型
    model.load_state_dict(torch.load(PRETRAINED_MODEL, map_location=device))
    print("Loaded pretrained model:", PRETRAINED_MODEL)

    # 微调时学习率要小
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
        model.train()
        train_loss = 0.0
        valid_train_batches = 0

        train_bar = tqdm(
            train_loader,
            desc=f"Fine-tune Epoch {epoch + 1}/{EPOCHS}",
            leave=True
        )

        for imgs, masks in train_bar:
            imgs = imgs.to(device)
            masks = masks.to(device)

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

        model.eval()
        val_loss = 0.0
        valid_val_batches = 0
        all_ious = []

        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)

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
            f"Fine-tune Epoch {epoch + 1}: "
            f"Train Loss={train_loss:.4f}, "
            f"Val Loss={val_loss:.4f}, "
            f"mIoU={miou:.4f}"
        )
        print("IoU per class:", mean_iou_per_class)

        if not np.isnan(miou) and miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), SAVE_MODEL)
            print("Saved best fine-tuned model:", SAVE_MODEL)

    print("Fine-tuning finished. Best mIoU:", best_miou)


if __name__ == "__main__":
    finetune()