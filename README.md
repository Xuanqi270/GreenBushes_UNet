# Greenbushes 锂矿遥感语义分割与变化分析

本项目基于 Sentinel-2 L2A 多光谱影像，对澳大利亚 Greenbushes 锂矿进行矿区功能区语义分割，并分析 2020—2025 年矿业扰动区的变化情况。

## 1. 项目概述

研究区为 Greenbushes 锂矿及其周边区域。项目使用 2020、2022、2024 和 2025 年 Sentinel-2 L2A 影像，结合 U-Net 模型识别主要矿业功能区，并统计不同年份的面积变化。

分类类别包括：

| 编号 | 类别 |
|---|---|
| 0 | 自然背景 |
| 1 | 露天采坑 |
| 2 | 加工厂区 |
| 3 | 尾矿库 |
| 4 | 废石堆 |

未标注区域设置为 `255`，在模型训练和精度评价中忽略。

## 2. 数据说明

使用的影像数据如下：

| 年份 | 卫星 | 产品级别 | 成像日期 | Tile |
|---|---|---|---|---|
| 2020 | Sentinel-2B | L2A | 2020-02-03 | T50HMH |
| 2022 | Sentinel-2B | L2A | 2022-02-02 | T50HMH |
| 2024 | Sentinel-2A | L2A | 2024-02-07 | T50HMH |
| 2025 | Sentinel-2B | L2A | 2025-02-06 | T50HMH |

每期影像构建为 10 通道特征：

```text
B2, B3, B4, B8, B11, B12, NDVI, NDWI, NDBI, BSI
```

其中 B11 和 B12 原始分辨率为 20 m，处理时重采样至 10 m。

## 3. 方法流程

主要处理流程包括：

1. Sentinel-2 影像裁剪与波段处理；
2. 计算 NDVI、NDWI、NDBI、BSI 指数；
3. 在 ArcGIS Pro 中人工标注训练样本；
4. 将矢量样本转换为栅格标签；
5. 切分影像 patch 和标签 patch；
6. 训练 U-Net 主模型；
7. 使用少量 2020 年样本进行模型微调；
8. 对四期影像进行整图预测；
9. 对分类结果进行后处理、面积统计和变化分析。

## 4. 模型设置

| 参数 | 设置 |
|---|---|
| 模型 | U-Net |
| 输入通道数 | 10 |
| 分类类别数 | 5 |
| Patch size | 128 × 128 |
| Stride | 32 |
| 损失函数 | Weighted CrossEntropyLoss |
| Ignore index | 255 |
| 类别权重 | [1.0, 2.0, 3.0, 3.0, 2.5] |

2024 和 2025 年影像使用 2025 主模型预测，2020 和 2022 年影像使用 2020 微调模型预测。

## 5. 项目结构

```text
GreenBushes_UNet/
├── data/
│   ├── image/
│   └── label/
├── patches/
├── patches_2020/
├── dataset/
├── dataset_2020/
├── models/
├── results/
│   ├── postprocess/
│   ├── vector/
│   ├── tables/
│   └── figures/
└── scripts/
```

## 6. 运行方式

```bash
# 生成训练 patch
python scripts/01_make_patches.py

# 划分训练集、验证集和测试集
python scripts/02_split_dataset.py

# 训练 U-Net 主模型
python scripts/03_train_unet.py

# 使用 2020 年样本进行微调
python scripts/05_finetune_2020.py

# 整图预测
python scripts/04_predict_full_image.py

# 分类结果后处理
python scripts/10_postprocess_all_years.py

# 面积统计
python scripts/11_area_statistics_clean_raster.py

# 精度评价
python scripts/15_evaluate_model.py
```

## 7. 结果概述

模型验证结果如下：

| 模型 | Overall Accuracy | Mean IoU | Mean F1 |
|---|---:|---:|---:|
| 2025 主模型 | 0.9999 | 0.9997 | 0.9999 |
| 2020 微调模型 | 0.9981 | 0.9921 | 0.9960 |

面积统计结果显示，矿业扰动区面积由 2020 年的 **7.44 km²** 增加至 2025 年的 **11.93 km²**，增长约 **60.4%**。

## 8. 说明

Sentinel-2 的空间分辨率为 10 m，对矿区内部道路、小型设施和采坑细节边界的表达有限。后续可以考虑加入更高分辨率影像、DEM、坡度和纹理特征，以进一步提升采坑边界和矿区功能区的分类效果。
