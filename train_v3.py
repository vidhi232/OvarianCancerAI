# ============================================
# OVARIAN CANCER CLASSIFICATION TRAINING
# WITH VISUALIZATIONS
# ============================================

import os
import cv2
import copy
import time
import timm
import torch
import random
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize

import albumentations as A
from albumentations.pytorch import ToTensorV2

import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from torch.cuda.amp import autocast, GradScaler

from collections import Counter

# =========================
# CONFIG
# =========================

DATASET_DIR = "OvarianCancer"

NUM_CLASSES = 5
BATCH_SIZE = 8
EPOCHS = 30
IMAGE_SIZE = 300

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

CLASS_NAMES = sorted(os.listdir(DATASET_DIR))

print("DEVICE:", DEVICE)
print("CLASSES:", CLASS_NAMES)

# =========================
# SEED
# =========================

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

seed_everything()

# =========================
# CLAHE + PREPROCESSING
# =========================

def preprocess_image(image):

    image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(image)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    image = cv2.merge((l, a, b))

    image = cv2.cvtColor(image, cv2.COLOR_LAB2RGB)

    return image

# =========================
# AUGMENTATION
# =========================

train_transform = A.Compose([

    A.Resize(IMAGE_SIZE, IMAGE_SIZE),

    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),

    A.Rotate(limit=30, p=0.5),

    A.RandomBrightnessContrast(
        brightness_limit=0.15,
        contrast_limit=0.15,
        p=0.5
    ),

    A.GaussNoise(p=0.3),

    A.Normalize(),

    ToTensorV2()

])

val_transform = A.Compose([

    A.Resize(IMAGE_SIZE, IMAGE_SIZE),

    A.Normalize(),

    ToTensorV2()

])

# =========================
# VISUALIZATION FUNCTIONS
# =========================

def save_clahe_visualization():

    sample_class = CLASS_NAMES[0]

    sample_dir = os.path.join(DATASET_DIR, sample_class)

    sample_img = os.listdir(sample_dir)[0]

    img_path = os.path.join(sample_dir, sample_img)

    original = cv2.imread(img_path)
    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    enhanced = preprocess_image(cv2.imread(img_path))

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(enhanced)
    plt.title("CLAHE Enhanced Image")
    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "clahe_comparison.png")
    )

    plt.close()

def save_augmentation_visualization():

    sample_class = CLASS_NAMES[0]

    sample_dir = os.path.join(DATASET_DIR, sample_class)

    sample_img = os.listdir(sample_dir)[0]

    img_path = os.path.join(sample_dir, sample_img)

    image = cv2.imread(img_path)
    image = preprocess_image(image)

    transformed = train_transform(image=image)["image"]

    transformed = transformed.permute(1, 2, 0).cpu().numpy()

    transformed = (transformed - transformed.min()) / (
        transformed.max() - transformed.min()
    )

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(transformed)
    plt.title("Augmented")
    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "augmentation_comparison.png")
    )

    plt.close()

save_clahe_visualization()
save_augmentation_visualization()

# =========================
# DATASET
# =========================

class OvarianDataset(Dataset):

    def __init__(self, image_paths, labels, transform=None):

        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):

        img_path = self.image_paths[idx]

        image = cv2.imread(img_path)

        image = preprocess_image(image)

        label = self.labels[idx]

        if self.transform:
            image = self.transform(image=image)["image"]

        return image, label

# =========================
# LOAD DATA
# =========================

image_paths = []
labels = []

for idx, class_name in enumerate(CLASS_NAMES):

    class_dir = os.path.join(DATASET_DIR, class_name)

    for img_name in os.listdir(class_dir):

        img_path = os.path.join(class_dir, img_name)

        image_paths.append(img_path)

        labels.append(idx)

image_paths = np.array(image_paths)
labels = np.array(labels)

# =========================
# CBAM ATTENTION
# =========================

class ChannelAttention(nn.Module):

    def __init__(self, in_planes, ratio=8):

        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg_out = self.fc(self.avg_pool(x))

        max_out = self.fc(self.max_pool(x))

        out = avg_out + max_out

        return self.sigmoid(out)

class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):

        super().__init__()

        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size,
            padding=kernel_size // 2,
            bias=False
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg_out = torch.mean(x, dim=1, keepdim=True)

        max_out, _ = torch.max(x, dim=1, keepdim=True)

        x = torch.cat([avg_out, max_out], dim=1)

        x = self.conv(x)

        return self.sigmoid(x)

class CBAM(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.ca = ChannelAttention(channels)

        self.sa = SpatialAttention()

    def forward(self, x):

        x = x * self.ca(x)

        x = x * self.sa(x)

        return x

# =========================
# MODEL
# =========================

class OvarianCancerModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.backbone = timm.create_model(
            "tf_efficientnetv2_s",
            pretrained=True,
            features_only=True
        )

        self.cbam = CBAM(256)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(

            nn.Linear(256, 512),

            nn.BatchNorm1d(512),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(512, NUM_CLASSES)

        )

    def forward(self, x):

        features = self.backbone(x)

        x = features[-1]

        x = self.cbam(x)

        x = self.pool(x)

        x = x.view(x.size(0), -1)

        x = self.classifier(x)

        return x

# =========================
# FOCAL LOSS
# =========================

class FocalLoss(nn.Module):

    def __init__(self, alpha=1, gamma=2):

        super().__init__()

        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):

        ce_loss = nn.CrossEntropyLoss()(inputs, targets)

        pt = torch.exp(-ce_loss)

        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        return focal_loss

# =========================
# METRIC STORAGE
# =========================

train_acc_history = []
val_acc_history = []

train_loss_history = []
val_loss_history = []

# =========================
# TRAINING LOOP
# =========================

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

best_acc = 0

fold_no = 1

final_targets = []
final_preds = []
final_probs = []

final_precision = 0
final_recall = 0
final_f1 = 0

for train_idx, val_idx in skf.split(image_paths, labels):

    print(f"\n========== FOLD {fold_no} ==========")

    train_paths = image_paths[train_idx]
    val_paths = image_paths[val_idx]

    train_labels = labels[train_idx]
    val_labels = labels[val_idx]

    train_dataset = OvarianDataset(
        train_paths,
        train_labels,
        transform=train_transform
    )

    val_dataset = OvarianDataset(
        val_paths,
        val_labels,
        transform=val_transform
    )

    class_count = Counter(train_labels)

    weights = [1.0 / class_count[label] for label in train_labels]

    sampler = WeightedRandomSampler(
        weights,
        len(weights)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = OvarianCancerModel().to(DEVICE)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=1e-4,
        steps_per_epoch=len(train_loader),
        epochs=EPOCHS
    )

    criterion = FocalLoss()

    scaler = GradScaler()

    for epoch in range(EPOCHS):

        model.train()

        train_preds = []
        train_targets = []

        running_loss = 0

        loop = tqdm(train_loader)

        for images, labels_batch in loop:

            images = images.to(DEVICE)
            labels_batch = labels_batch.to(DEVICE)

            optimizer.zero_grad()

            with autocast():

                outputs = model(images)

                loss = criterion(outputs, labels_batch)

            scaler.scale(loss).backward()

            scaler.step(optimizer)

            scaler.update()

            scheduler.step()

            running_loss += loss.item()

            preds = torch.argmax(outputs, dim=1)

            train_preds.extend(preds.cpu().numpy())

            train_targets.extend(labels_batch.cpu().numpy())

        train_acc = accuracy_score(
            train_targets,
            train_preds
        )

        train_loss = running_loss / len(train_loader)

        # ======================
        # VALIDATION
        # ======================

        model.eval()

        val_preds = []
        val_targets = []

        val_probs = []

        top3_correct = 0

        val_running_loss = 0

        with torch.no_grad():

            for images, labels_batch in val_loader:

                images = images.to(DEVICE)
                labels_batch = labels_batch.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, labels_batch)

                val_running_loss += loss.item()

                probs = torch.softmax(outputs, dim=1)

                preds = torch.argmax(probs, dim=1)

                val_preds.extend(preds.cpu().numpy())

                val_targets.extend(labels_batch.cpu().numpy())

                val_probs.extend(probs.cpu().numpy())

                top3 = torch.topk(probs, 3, dim=1).indices

                for i in range(len(labels_batch)):

                    if labels_batch[i] in top3[i]:

                        top3_correct += 1

        val_acc = accuracy_score(val_targets, val_preds)

        val_loss = val_running_loss / len(val_loader)

        precision = precision_score(
            val_targets,
            val_preds,
            average="weighted"
        )

        recall = recall_score(
            val_targets,
            val_preds,
            average="weighted"
        )

        f1 = f1_score(
            val_targets,
            val_preds,
            average="weighted"
        )

        val_targets_bin = label_binarize(
            val_targets,
            classes=[0,1,2,3,4]
        )

        auc_score = roc_auc_score(
            val_targets_bin,
            np.array(val_probs),
            multi_class="ovr"
        )

        top3_acc = top3_correct / len(val_dataset)

        print(f"\nEpoch {epoch+1}/{EPOCHS}")

        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")

        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")

        print(f"AUC Score: {auc_score:.4f}")

        print(f"Top-3 Accuracy: {top3_acc:.4f}")

        train_acc_history.append(train_acc)
        val_acc_history.append(val_acc)

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        if val_acc > best_acc:

            best_acc = val_acc

            final_targets = val_targets
            final_preds = val_preds
            final_probs = val_probs

            final_precision = precision
            final_recall = recall
            final_f1 = f1

            torch.save(
                model.state_dict(),
                "models/best_model_v3.pth"
            )

            print("BEST MODEL SAVED!")

    fold_no += 1

# =========================
# ACCURACY CURVE
# =========================

plt.figure(figsize=(10, 5))

plt.plot(train_acc_history, label="Train Accuracy")
plt.plot(val_acc_history, label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.title("Training vs Validation Accuracy")

plt.legend()

plt.savefig(
    os.path.join(OUTPUT_DIR, "accuracy_curve.png")
)

plt.close()

# =========================
# LOSS CURVE
# =========================

plt.figure(figsize=(10, 5))

plt.plot(train_loss_history, label="Train Loss")
plt.plot(val_loss_history, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("Training vs Validation Loss")

plt.legend()

plt.savefig(
    os.path.join(OUTPUT_DIR, "loss_curve.png")
)

plt.close()

# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(
    final_targets,
    final_preds
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png")
)

plt.close()

# =========================
# ROC CURVE
# =========================

final_targets_bin = label_binarize(
    final_targets,
    classes=[0,1,2,3,4]
)

plt.figure(figsize=(8, 6))

for i in range(NUM_CLASSES):

    fpr, tpr, _ = roc_curve(
        final_targets_bin[:, i],
        np.array(final_probs)[:, i]
    )

    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{CLASS_NAMES[i]} (AUC={roc_auc:.2f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.savefig(
    os.path.join(OUTPUT_DIR, "roc_curve.png")
)

plt.close()

# =========================
# METRICS BAR CHART
# =========================

metrics = [
    final_precision,
    final_recall,
    final_f1
]

metric_names = [
    "Precision",
    "Recall",
    "F1 Score"
]

plt.figure(figsize=(7, 5))

bars = plt.bar(metric_names, metrics)

for bar in bars:

    yval = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        yval,
        round(yval, 3),
        ha='center',
        va='bottom'
    )

plt.ylim(0, 1)

plt.title("Precision / Recall / F1 Score")

plt.savefig(
    os.path.join(OUTPUT_DIR, "metrics_bar_chart.png")
)

plt.close()

print("\nTRAINING COMPLETE")

print(f"\nBEST VALIDATION ACCURACY: {best_acc:.4f}")

print("\nALL VISUALIZATIONS SAVED IN outputs/")