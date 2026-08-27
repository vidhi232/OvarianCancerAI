# Ovarian Cancer Histopathology Classification using Deep Learning

## Overview

This project presents an explainable deep learning framework for multiclass ovarian cancer histopathology image classification.

The proposed framework combines EfficientNetV2-S as the backbone with the Convolutional Block Attention Module (CBAM) for attention-guided feature refinement. The pipeline also incorporates CLAHE-based image enhancement, data augmentation, transfer learning, Focal Loss, Weighted Random Sampling, and Stratified 5-Fold Cross-Validation.

Explainable AI is incorporated to visualize the regions contributing to model predictions.

---

## Dataset

**Dataset:** Ovarian Cancer and Subtypes Dataset Histopathology

**Total Images:** 498

**Number of Classes:** 5

### Classes

- Clear_Cell
- Endometri
- Mucinous
- Non_Cancerous
- Serous

---

## Methodology

### Image Preprocessing

- Image resizing to 300 × 300 pixels
- RGB conversion
- CLAHE-based contrast enhancement
- Image normalization

### Data Augmentation

Training images are augmented using:

- Horizontal Flip
- Vertical Flip
- Random Rotation
- Random Brightness and Contrast
- Gaussian Noise

### Deep Learning Architecture

- EfficientNetV2-S backbone
- ImageNet pretrained weights
- CBAM attention module
- Adaptive Average Pooling
- Fully Connected Classification Head
- Batch Normalization
- ReLU activation
- Dropout Regularization

### Class Imbalance Handling

- Weighted Random Sampling
- Focal Loss

### Training Strategy

- Stratified 5-Fold Cross-Validation
- AdamW Optimizer
- OneCycle Learning Rate Scheduler
- Weight Decay
- Mixed Precision Training

---

## Explainable AI

The framework incorporates Grad-CAM-based visualization to identify image regions contributing to model predictions.

The generated visualizations help analyze whether the model focuses on diagnostically relevant tissue regions.

---

## Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Top-3 Accuracy
- Confusion Matrix
- ROC Curves

---

## Results

The current best recorded validation results include:

| Metric | Score |
|---|---:|
| Best Validation Accuracy | 92.93% |
| Top-3 Accuracy | 96.97% |

Additional evaluation results and visualization outputs are available in the `outputs/` directory.

---

## Project Structure

```text
OvarianCancer/
│
├── dataset/
│
├── outputs/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── metrics_bar_chart.png
│   ├── clahe_comparison.png
│   └── augmentation_comparison.png
│
├── models/
│   └── best_model_v3.pth
│
├── train_v3.py
│
└── README.md