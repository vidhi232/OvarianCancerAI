import torch
import torch.nn as nn
import timm
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
import torch.nn.functional as F

# =========================
# DEVICE
# =========================

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

print(f"\nUSING DEVICE: {device}")

# =========================
# CLASS NAMES
# =========================

class_names = [
    "Clear_Cell",
    "Endometri",
    "Mucinous",
    "Non_Cancerous",
    "Serous"
]

# =========================
# CBAM BLOCKS
# =========================

class ChannelAttention(nn.Module):

    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()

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
        super(SpatialAttention, self).__init__()

        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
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
        super(CBAM, self).__init__()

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

    def __init__(self, num_classes=5):

        super(OvarianCancerModel, self).__init__()

        self.backbone = timm.create_model(
            "tf_efficientnetv2_s",
            pretrained=False,
            features_only=True
        )

        self.cbam = CBAM(256)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(

            nn.Linear(256, 512),

            nn.BatchNorm1d(512),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(512, num_classes)
        )

    def forward(self, x):

        features = self.backbone(x)

        x = features[-1]

        x = self.cbam(x)

        x = self.pool(x)

        x = x.view(x.size(0), -1)

        out = self.classifier(x)

        return out

# =========================
# LOAD MODEL
# =========================

model = OvarianCancerModel().to(device)

model.load_state_dict(
    torch.load(
        "models/best_model_v3.pth",
        map_location=device
    )
)

model.eval()

print("\nMODEL LOADED SUCCESSFULLY")

# =========================
# IMAGE TRANSFORM
# =========================

transform = transforms.Compose([

    transforms.Resize((300, 300)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# LOAD IMAGE
# =========================

image_path = "test.jpg"

image = Image.open(image_path).convert("RGB")

input_tensor = transform(image).unsqueeze(0).to(device)

# =========================
# FORWARD PASS
# =========================

features = model.backbone(input_tensor)

feature_map = features[-1]

feature_map.requires_grad_(True)

x = model.cbam(feature_map)

x = model.pool(x)

x = x.view(x.size(0), -1)

output = model.classifier(x)

# =========================
# TOP 3 PREDICTIONS
# =========================

probabilities = F.softmax(output, dim=1)

top3_prob, top3_catid = torch.topk(probabilities, 3)

print("\n========== TOP 3 PREDICTIONS ==========\n")

for i in range(3):

    class_name = class_names[top3_catid[0][i]]

    confidence = top3_prob[0][i].item() * 100

    print(f"{i+1}. {class_name} --> {confidence:.2f}%")

# =========================
# GRADCAM
# =========================

pred_class = output.argmax(dim=1)

model.zero_grad()

output[0, pred_class].backward()

grads = feature_map.grad

weights = grads.mean(dim=(2, 3), keepdim=True)

cam = (weights * feature_map).sum(dim=1).squeeze()

cam = F.relu(cam)

cam = cam.detach().cpu().numpy()

cam = cv2.resize(cam, (300, 300))

cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

# =========================
# HEATMAP
# =========================

original = cv2.imread(image_path)

original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

original = cv2.resize(original, (300, 300))

heatmap = cv2.applyColorMap(
    np.uint8(255 * cam),
    cv2.COLORMAP_JET
)

heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

overlay = heatmap * 0.4 + original * 0.6

# =========================
# DISPLAY
# =========================

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)

plt.imshow(original)

plt.title("Original Image")

plt.axis("off")

plt.subplot(1, 3, 2)

plt.imshow(heatmap)

plt.title("GradCAM Heatmap")

plt.axis("off")

plt.subplot(1, 3, 3)

plt.imshow(np.uint8(overlay))

plt.title("Explainable AI Overlay")

plt.axis("off")

plt.tight_layout()

plt.show()