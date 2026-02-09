import os
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms, models
import torch.nn as nn

def load_model(weights_path="runs/best_resnet18_cpu.pt"):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, x, class_idx):
        self.model.zero_grad()
        logits = self.model(x)
        score = logits[:, class_idx].sum()
        score.backward()

        grads = self.gradients       # [B,C,H,W]
        acts  = self.activations     # [B,C,H,W]
        weights = grads.mean(dim=(2,3), keepdim=True)  # [B,C,1,1]
        cam = (weights * acts).sum(dim=1, keepdim=True)  # [B,1,H,W]
        cam = F.relu(cam)
        cam = cam.squeeze(0).squeeze(0).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
        return cam, logits.detach()

def overlay_cam(img_rgb, cam, alpha=0.35):
    img = np.array(img_rgb)
    h, w = img.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heat = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    out = np.clip((1 - alpha) * img + alpha * heat, 0, 255).astype(np.uint8)
    return out

def main():
    os.makedirs("runs/gradcam", exist_ok=True)

    df = pd.read_csv("data/test_labels.csv")
    # 5 benign + 5 malignant örnek seç
    df0 = df[df["label"] == 0].sample(5, random_state=42)
    df1 = df[df["label"] == 1].sample(5, random_state=42)
    dfS = pd.concat([df0, df1], ignore_index=True)

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    model = load_model()
    # ResNet18 için en iyi hedef katman: layer4'ün son bloğu
    target_layer = model.layer4[-1]
    cammer = GradCAM(model, target_layer)

    for i, row in dfS.iterrows():
        path = row["path"]
        true_y = int(row["label"])

        img = Image.open(path).convert("RGB")
        x = tfm(img).unsqueeze(0)

        # malignant sınıfı (1) için CAM üretelim
        cam, logits = cammer(x, class_idx=1)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred = int(np.argmax(probs))

        over = overlay_cam(img, cam)

        out_path = f"runs/gradcam/{i}_true{true_y}_pred{pred}_p1{probs[1]:.3f}.png"
        Image.fromarray(over).save(out_path)

    print("✅ Grad-CAM görselleri kaydedildi: runs/gradcam/")

if __name__ == "__main__":
    main()
