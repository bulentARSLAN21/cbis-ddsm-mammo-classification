import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
import matplotlib.pyplot as plt

from torchvision import transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, roc_auc_score

from dataset import CSVDataset

def load_model(weights_path="runs/best_resnet18_cpu.pt"):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model

def get_probs(model, loader):
    all_y, all_p = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            p1 = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_p.extend(p1.tolist())
            all_y.extend(y.numpy().tolist())
    return np.array(all_y), np.array(all_p)

def main():
    os.makedirs("runs/plots", exist_ok=True)

    threshold = 0.30  # A hedefi için sabit

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    test_ds = CSVDataset("data/test_labels.csv", transform=tfm)
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)

    model = load_model()
    y_true, p1 = get_probs(model, test_loader)

    auc = roc_auc_score(y_true, p1)
    y_pred = (p1 >= threshold).astype(int)

    # Confusion Matrix plot
    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    plt.imshow(cm)
    plt.title(f"Confusion Matrix (thr={threshold})")
    plt.xlabel("Pred")
    plt.ylabel("True")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.tight_layout()
    plt.savefig("runs/plots/confusion_matrix.png", dpi=200)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, p1)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0,1], [0,1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("runs/plots/roc_curve.png", dpi=200)
    plt.close()

    # PR curve
    prec, rec, _ = precision_recall_curve(y_true, p1)
    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig("runs/plots/pr_curve.png", dpi=200)
    plt.close()

    # Kaydet: olasılıklar (istersen raporda tablo/analiz için)
    df = pd.read_csv("data/test_labels.csv")
    df["p_malignant"] = p1
    df["pred_thr_0p30"] = y_pred
    df.to_csv("runs/plots/test_predictions.csv", index=False)

    print("✅ Grafikler kaydedildi: runs/plots/")
    print("AUC:", round(auc, 4), "threshold:", threshold)

if __name__ == "__main__":
    main()
