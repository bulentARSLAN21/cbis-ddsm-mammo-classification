import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
from sklearn.metrics import roc_auc_score, classification_report
from tqdm import tqdm

from dataset import CSVDataset

def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    all_y, all_p = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist()
            all_p.extend(probs)
            all_y.extend(y.numpy().tolist())
    auc = roc_auc_score(all_y, all_p)
    preds = [1 if p >= threshold else 0 for p in all_p]
    return auc, all_y, preds, all_p

def malignant_recall(y_true, y_pred):
    tp = sum((yy == 1 and pp == 1) for yy, pp in zip(y_true, y_pred))
    fn = sum((yy == 1 and pp == 0) for yy, pp in zip(y_true, y_pred))
    return tp / (tp + fn + 1e-9)

def main():
    device = torch.device("cpu")
    os.makedirs("runs", exist_ok=True)

    train_csv = "data/train_labels.csv"
    val_csv   = "data/val_labels.csv"
    test_csv  = "data/test_labels.csv"

    # CPU için hızlı ve stabil ayarlar
    img_size = 224
    batch_size = 8      # CPU + RAM 16GB için güvenli
    epochs = 10         # biraz artırdık (istersen 8 de kalabilir)

    train_tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    eval_tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    train_ds = CSVDataset(train_csv, transform=train_tfm)
    val_ds   = CSVDataset(val_csv, transform=eval_tfm)
    test_ds  = CSVDataset(test_csv, transform=eval_tfm)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)

    # ---- Fine-tuning: önce hepsini dondur, sonra layer3+layer4+fc aç ----
    for name, p in model.named_parameters():
        p.requires_grad = False

    for name, p in model.named_parameters():
        if name.startswith("layer4") or name.startswith("layer3") or name.startswith("fc"):
            p.requires_grad = True

    # ---- Weighted loss: malignant (1) daha önemli ----
    # senin train dağılımın: 0=1217, 1=955 -> w1 ~ 1.27
    w0 = 1.0
    w1 = 1217 / 955
    class_weights = torch.tensor([w0, w1], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # LR düşürdük (fine-tune için daha stabil)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4)

    best_auc = -1.0
    best_threshold = 0.5  # val’den seçeceğiz

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            total += loss.item()

        # Val AUC + threshold taraması (recall için)
        val_auc, val_y, _, val_p = evaluate(model, val_loader, device, threshold=0.5)

        best_t, best_rec = 0.5, -1.0
        for t in [0.30, 0.35, 0.40, 0.45, 0.50]:
            _, y_true, y_pred, _ = evaluate(model, val_loader, device, threshold=t)
            rec1 = malignant_recall(y_true, y_pred)
            if rec1 > best_rec:
                best_rec, best_t = rec1, t

        print(
            f"\nEpoch {epoch} loss={total/len(train_loader):.4f} "
            f"val_auc={val_auc:.4f} best_t={best_t} val_recall_malignant={best_rec:.4f}"
        )

        if val_auc > best_auc:
            best_auc = val_auc
            best_threshold = best_t
            torch.save(model.state_dict(), "runs/best_resnet18_cpu.pt")
            print("✅ best model saved.")

    # Test (best_threshold ile)
    model.load_state_dict(torch.load("runs/best_resnet18_cpu.pt", map_location="cpu"))
    test_auc, y_true, y_pred, _ = evaluate(model, test_loader, device, threshold=best_threshold)
    print("\n=== TEST ===")
    print("AUC:", round(test_auc, 4), "| threshold:", best_threshold)
    print(classification_report(y_true, y_pred, digits=4))

if __name__ == "__main__":
    main()

