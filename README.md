# Ovarian Cancer Histopathology Classification using Deep Learning

## Overview
This project presents a research-grade deep learning framework for ovarian cancer subtype classification from histopathology images using EfficientNetV2 and CBAM Attention Mechanism.

The system classifies ovarian tissue images into multiple categories while also providing Explainable AI visualizations using Grad-CAM++ for medical interpretability.

---

# Dataset

Dataset Used:
Ovarian Cancer & Subtypes Dataset Histopathology

Classes:
- Clear_Cell
- Endometri
- Mucinous
- Non_Cancerous
- Serous

---

# Project Features

## Advanced Deep Learning Architecture
- EfficientNetV2 Backbone
- CBAM Attention Module
- Transfer Learning
- Fine Tuning

## Research-Level Techniques
- Stratified 5-Fold Cross Validation
- Data Augmentation
- Label Smoothing
- Dropout Regularization
- Learning Rate Scheduling

## Explainable AI
- Grad-CAM++
- Heatmap Visualization
- Top-3 Prediction Confidence

---

# Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- AUC Score
- Top-3 Accuracy

---

# Best Results

| Metric | Score |
|---|---|
| Best Validation Accuracy | 92.93% |
| Top-3 Accuracy | 96.97% |

---

# Training

```bash
python train_v3.py