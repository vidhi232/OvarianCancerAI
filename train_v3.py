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

DATASET_DIR = "dataset"

NUM_CLASSES = 5
BATCH_SIZE = 8
EPOCHS = 30
IMAGE_SIZE = 300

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
# CLAHE + STAIN NORMALIZATION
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
# TRAINING LOOP
# =========================

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

best_acc = 0

fold_no = 1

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

        # ======================
        # VALIDATION
        # ======================

        model.eval()

        val_preds = []
        val_targets = []

        val_probs = []

        top3_correct = 0

        val_loss = 0

        with torch.no_grad():

            for images, labels_batch in val_loader:

                images = images.to(DEVICE)
                labels_batch = labels_batch.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, labels_batch)

                val_loss += loss.item()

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

        if val_acc > best_acc:

            best_acc = val_acc

            torch.save(
                model.state_dict(),
                "models/best_model_v3.pth"
            )

            print("BEST MODEL SAVED!")

    fold_no += 1

print("\nTRAINING COMPLETE")

print(f"\nBEST VALIDATION ACCURACY: {best_acc:.4f}")