import os
import cv2
import timm
import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

import torch.nn as nn

from torchvision import transforms

# =========================
# CONFIG
# =========================

MODEL_PATH = "models/best_model_v3.pth"

TEST_IMAGE = "test.JPG"

DATASET_DIR = "OvarianCancer"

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

CLASS_NAMES = sorted([
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, d))
])

NUM_CLASSES = len(CLASS_NAMES)

print("DEVICE:", DEVICE)
print("CLASSES:", CLASS_NAMES)

# =========================
# PREPROCESSING
# =========================

def preprocess_image_cv(image):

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

transform = transforms.Compose([

    transforms.ToPILImage(),

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])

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
# LOAD MODEL
# =========================

model = OvarianCancerModel().to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint)

model.eval()

print("\nMODEL LOADED SUCCESSFULLY")

# =========================
# LOAD TEST IMAGE
# =========================

original_bgr = cv2.imread(TEST_IMAGE)

if original_bgr is None:
    raise FileNotFoundError(f"Image not found: {TEST_IMAGE}")

processed_rgb = preprocess_image_cv(original_bgr)

input_tensor = transform(processed_rgb).unsqueeze(0).to(DEVICE)

# =========================
# PREDICTION
# =========================

with torch.no_grad():

    outputs = model(input_tensor)

    probs = torch.softmax(outputs, dim=1)

    pred_class = torch.argmax(probs, dim=1).item()

prediction = CLASS_NAMES[pred_class]

confidence = probs[0][pred_class].item() * 100

print("\n========== PREDICTION ==========")

print(f"Predicted Class : {prediction}")

print(f"Confidence      : {confidence:.2f}%")

# =========================
# GRAD-CAM
# =========================

gradients = None
activations = None

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

def forward_hook(module, input, output):
    global activations
    activations = output

target_layer = model.backbone.feature_info[-1]["module"]

layer = dict(model.backbone.named_modules())[target_layer]

layer.register_forward_hook(forward_hook)

layer.register_full_backward_hook(backward_hook)

# Forward pass again
outputs = model(input_tensor)

target = outputs[0][pred_class]

model.zero_grad()

target.backward()

# =========================
# CREATE HEATMAP
# =========================

pooled_gradients = torch.mean(
    gradients,
    dim=[0, 2, 3]
)

activations = activations.detach()[0]

for i in range(activations.shape[0]):

    activations[i, :, :] *= pooled_gradients[i]

heatmap = torch.mean(activations, dim=0).cpu().numpy()

heatmap = np.maximum(heatmap, 0)

heatmap /= np.max(heatmap)

heatmap = cv2.resize(
    heatmap,
    (processed_rgb.shape[1], processed_rgb.shape[0])
)

heatmap = np.uint8(255 * heatmap)

heatmap = cv2.applyColorMap(
    heatmap,
    cv2.COLORMAP_JET
)

overlay = cv2.addWeighted(
    cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2BGR),
    0.6,
    heatmap,
    0.4,
    0
)

# =========================
# SAVE GRADCAM
# =========================

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(processed_rgb)
plt.title("CLAHE Enhanced")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.title(f"Grad-CAM\n{prediction}")
plt.axis("off")

plt.tight_layout()

save_path = os.path.join(
    OUTPUT_DIR,
    "gradcam_result.png"
)

plt.savefig(save_path)

plt.close()

print(f"\nGrad-CAM saved to: {save_path}")

print("\nTESTING COMPLETE")