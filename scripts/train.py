import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
from tqdm import tqdm


# 1. Focal Loss Definition
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.35, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(reduction="none")

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


# 2. Dataset Definition with Shortcut Defense (Border Crop + CLAHE)
class ChestXRayDataset(Dataset):
    def __init__(self, df, is_train=False):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.imread(row["filepath"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros((224, 224), dtype=np.uint8)

        # Shortcut defense: 5% margin crop
        h, w = img.shape
        img = img[int(h * 0.05):int(h * 0.95), int(w * 0.05):int(w * 0.95)]

        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        img = cv2.resize(img, (224, 224))

        # Augmentation for training
        if self.is_train:
            if np.random.rand() > 0.5:
                img = cv2.flip(img, 1)  # horizontal flip

        tensor = np.stack([img] * 3, axis=-1).astype(np.float32) / 255.0
        tensor = (tensor - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        tensor = torch.tensor(tensor, dtype=torch.float32).permute(2, 0, 1)

        return tensor, torch.tensor(row["label"], dtype=torch.long)


def evaluate_and_plot(model, loader, device, output_dir="models"):
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    # 1. Metrics
    report = classification_report(all_targets, all_preds, target_names=["NORMAL", "PNEUMONIA"], output_dict=True)
    auc = roc_auc_score(all_targets, all_probs)
    print("\n=== Final Test Evaluation ===")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Pneumonia Recall (Sensitivity): {report['PNEUMONIA']['recall']*100:.2f}%")
    print(f"Normal Specificity: {report['NORMAL']['recall']*100:.2f}%")

    os.makedirs(output_dir, exist_ok=True)

    # 2. Confusion Matrix Plot
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Pneumonia"],
                yticklabels=["Normal", "Pneumonia"])
    plt.title(f"PneumoScan DenseNet-121 Confusion Matrix\n(ROC-AUC: {auc:.3f})")
    plt.ylabel("Ground Truth")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to {cm_path}")

    # 3. ROC Curve Plot
    fpr, tpr, thresholds = roc_curve(all_targets, all_probs)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="#2563eb", lw=2, label=f"DenseNet-121 (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity / Recall)")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_path = os.path.join(output_dir, "roc_curve.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"Saved ROC curve plot to {roc_path}")

    return report, auc


def run_training(epochs=5, batch_size=16, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Starting training on device: {device}")

    manifest_csv = "data/patient_aware_splits.csv"
    if not os.path.exists(manifest_csv):
        raise FileNotFoundError(f"Missing {manifest_csv}. Run scripts/split_data.py first.")

    df = pd.read_csv(manifest_csv)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    train_ds = ChestXRayDataset(train_df, is_train=True)
    val_ds = ChestXRayDataset(val_df, is_train=False)
    test_ds = ChestXRayDataset(test_df, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = timm.create_model("densenet121", pretrained=True, num_classes=2)
    model.to(device)

    criterion = FocalLoss(alpha=0.35, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    best_val_recall = 0.0
    os.makedirs("models", exist_ok=True)
    best_weights_path = "models/best_densenet.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Validation
        model.eval()
        p_correct, p_total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = torch.argmax(model(imgs), dim=1)
                p_mask = labels == 1
                p_total += p_mask.sum().item()
                p_correct += (preds[p_mask] == 1).sum().item()

        val_recall = p_correct / p_total if p_total > 0 else 0
        print(f"Epoch {epoch:02d} | Avg Loss: {train_loss/len(train_loader):.4f} | Val Pneumonia Recall: {val_recall*100:.2f}%")

        if val_recall > best_val_recall:
            best_val_recall = val_recall
            torch.save(model.state_dict(), best_weights_path)
            print(f"--> [Checkpoint] Saved new best model to {best_weights_path} (Recall: {val_recall*100:.2f}%)")

    # Load best weights and evaluate on test set
    if os.path.exists(best_weights_path):
        model.load_state_dict(torch.load(best_weights_path, map_location=device))
    evaluate_and_plot(model, test_loader, device)


if __name__ == "__main__":
    run_training(epochs=5, batch_size=16)
