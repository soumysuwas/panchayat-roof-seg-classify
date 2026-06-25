# Panchayat Rooftop Segmentation & Material Classification

Code accompanying the MTech thesis  
**"Rooftop Segmentation and Material Classification from UAV Imagery of Indian Villages"**  
Soumy Suwas — AI24MTECH14001 — IIT Hyderabad, 2026  
Supervisor: Dr. Abhinav Kumar

---

## Overview

A two-stage deep learning pipeline for processing SVAMITVA UAV orthophotos:

1. **Stage 1 — Binary roof segmentation** across twelve model configurations (UNet++, FPN, MAnet, UPerNet, SegFormer, DINOv3+LoRA, SAM-UNet). Best result: UPerNet + ConvNeXt-Large at test IoU **0.9072**.
2. **Stage 2 — Roof material classification** into four classes (RCC, Tiled, Tin, Others → binary Pakka/Kachha). Best result: EfficientNetV2-S fine-tune at binary F1 **0.8192**.

Cross-domain transfer to the public AIRS benchmark (Christchurch NZ) reaches micro IoU **0.9208** with the same architecture (preliminary, 3-epoch probe).

---

## Dataset

The Panchayat UAV imagery is proprietary to the Ministry of Panchayati Raj, Government of India, and **cannot be redistributed**. Access must be arranged directly through the SVAMITVA scheme.

The AIRS dataset (857 training tiles, public labels) is available from the original authors: [Chen et al., ISPRS JPRS 2019](https://doi.org/10.1016/j.isprsjprs.2018.11.011).

---

## Environment

```bash
pip install torch torchvision pytorch-lightning segmentation-models-pytorch \
            timm transformers peft rasterio scikit-learn
```

Tested with Python 3.10, PyTorch 2.1, CUDA 12.2.  
Training runs were executed on Modal.com (A100-40GB / H100-80GB).

---

## Code Structure

```
panchayat-roof-seg-classify/
├── data_processing/       # GeoTIFF → patch pipeline, stratified split
├── segmentation/          # train.py, eval.py for all WF-A to WF-I
├── foundation_models/     # DINOv3+LoRA (DPT head), SAM-UNet
├── classification/        # EfficientNetV2-S fine-tune (B3), DINOv2 probe (B1)
├── ensemble/              # Dirichlet-weighted ensemble inference
└── airs/                  # AIRS training & evaluation scripts (v004)
```

> Code release in progress. Full scripts will be pushed here once the companion paper submission is complete.

---

## Key Results

| Model | Val IoU | Test IoU | Test F1 |
|---|---|---|---|
| UPerNet + ConvNeXt-L (WF-H) | 0.9057 | 0.9072 | 0.9513 |
| 8-model Ensemble | — | 0.9110 | 0.9534 |
| DINOv3 ViT-L/16 + LoRA | — | 0.8489 | 0.9183 |
| SAM-UNet (ResNet-50 fallback) | — | 0.8427 | 0.9146 |

Classification (EfficientNetV2-S, B3): 4-class macro-F1 = 0.541, binary Pakka/Kachha F1 = 0.819, Cohen's κ = 0.41.

---

## Citation

If you use this work, please cite:

```
@mastersthesis{suwas2026panchayat,
  author = {Soumy Suwas},
  title  = {Rooftop Segmentation and Material Classification from
            UAV Imagery of Indian Villages},
  school = {Indian Institute of Technology Hyderabad},
  year   = {2026},
}
```
