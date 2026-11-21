import argparse
import json
import os
import random
import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import yaml


def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False


class FocalLoss(nn.Module):

  def __init__(self, alpha=0.35, gamma=2.0):
    super().__init__()
    self.alpha = alpha
    self.gamma = gamma
    self.ce = nn.CrossEntropyLoss(reduction="none")

  def forward(self, inputs, targets):
    ce_loss = self.ce(inputs, targets)
    pt = torch.exp(-ce_loss)
    focal_loss = self.alpha * ((1 - pt) ** self.gamma) * ce_loss
    return focal_loss.mean()


class ChestXRayDataset(Dataset):

  def __init__(self, df, img_size=224, crop_margin=0.05, clahe_clip=2.0, is_train=False):
    self.df = df.reset_index(drop=True)
    self.img_size = img_size
    self.crop_margin = crop_margin
    self.clahe_clip = clahe_clip
    self.is_train = is_train

  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    row = self.df.iloc[idx]
    img = cv2.imread(row["filepath"], cv2.IMREAD_GRAYSCALE)
    if img is None:
      img = np.zeros((self.img_size, self.img_size), dtype=np.uint8)

    # Shortcut defense: margin crop
    h, w = img.shape
    top = int(h * self.crop_margin)
    bottom = int(h * (1.0 - self.crop_margin))
    left = int(w * self.crop_margin)
    right = int(w * (1.0 - self.crop_margin))
    if bottom > top and right > left:
      img = img[top:bottom, left:right]

    # Contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
    img = clahe.apply(img)
    img = cv2.resize(img, (self.img_size, self.img_size))

    if self.is_train and np.random.rand() > 0.5:
      img = cv2.flip(img, 1)

    tensor = np.stack([img] * 3, axis=-1).astype(np.float32) / 255.0
    tensor = (tensor - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = torch.tensor(tensor, dtype=torch.float32).permute(2, 0, 1)

    return tensor, torch.tensor(row["label"], dtype=torch.long)


def evaluate_val(model, loader, criterion, device):
  model.eval()
  total_loss = 0.0
  p_correct = 0
  p_total = 0
  all_correct = 0
  total_samples = 0

  with torch.no_grad():
    for imgs, labels in loader:
      imgs, labels = imgs.to(device), labels.to(device)
      outputs = model(imgs)
      loss = criterion(outputs, labels)
      total_loss += loss.item() * imgs.size(0)

      preds = torch.argmax(outputs, dim=1)
      all_correct += (preds == labels).sum().item()
      total_samples += labels.size(0)

      p_mask = labels == 1
      p_total += p_mask.sum().item()
      p_correct += (preds[p_mask] == 1).sum().item()

  avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
  accuracy = all_correct / total_samples if total_samples > 0 else 0.0
  p_recall = p_correct / p_total if p_total > 0 else 0.0

  return avg_loss, accuracy, p_recall


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--config", type=str, default="configs/densenet121.yaml")
  args = parser.parse_args()

  with open(args.config, "r") as f:
    cfg = yaml.safe_load(f)

  set_seed(cfg.get("seed", 42))
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"[PneumoScan Train] Using device: {device}")
  print(f"[PneumoScan Train] Loaded config from: {args.config}")

  manifest_path = cfg["dataset"]["manifest_path"]
  if not os.path.exists(manifest_path):
    raise FileNotFoundError(f"Manifest not found: {manifest_path}")

  df = pd.read_csv(manifest_path)
  train_df = df[df["split"] == "train"]
  val_df = df[df["split"] == "val"]

  print(f"[PneumoScan Train] Train samples: {len(train_df)}, Val samples: {len(val_df)}")
  print("[PneumoScan Train] NOTE: Test split is strictly isolated and will NOT be accessed during training.")

  train_ds = ChestXRayDataset(
      train_df,
      img_size=cfg["dataset"]["img_size"],
      crop_margin=cfg["dataset"]["crop_margin"],
      clahe_clip=cfg["dataset"]["clahe_clip"],
      is_train=True,
  )
  val_ds = ChestXRayDataset(
      val_df,
      img_size=cfg["dataset"]["img_size"],
      crop_margin=cfg["dataset"]["crop_margin"],
      clahe_clip=cfg["dataset"]["clahe_clip"],
      is_train=False,
  )

  batch_size = cfg["training"]["batch_size"]
  train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
  val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

  model = timm.create_model(
      cfg["model"]["name"],
      pretrained=cfg["model"]["pretrained"],
      num_classes=cfg["model"]["num_classes"],
  )
  model.to(device)

  criterion = FocalLoss(
      alpha=cfg["training"]["focal_loss_alpha"],
      gamma=cfg["training"]["focal_loss_gamma"],
  )
  optimizer = torch.optim.AdamW(
      model.parameters(),
      lr=float(cfg["training"]["lr"]),
      weight_decay=float(cfg["training"]["weight_decay"]),
  )

  epochs = cfg["training"]["epochs"]
  best_val_loss = float("inf")
  weights_path = cfg["model"]["weights_path"]
  os.makedirs(os.path.dirname(weights_path), exist_ok=True)
  os.makedirs("results", exist_ok=True)

  history = []

  for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0
    total_train = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
    for imgs, labels in pbar:
      imgs, labels = imgs.to(device), labels.to(device)
      optimizer.zero_grad()
      outputs = model(imgs)
      loss = criterion(outputs, labels)
      loss.backward()
      optimizer.step()

      running_loss += loss.item() * imgs.size(0)
      total_train += labels.size(0)
      pbar.set_postfix({"train_loss": f"{loss.item():.4f}"})

    epoch_train_loss = running_loss / total_train if total_train > 0 else 0.0
    val_loss, val_acc, val_recall = evaluate_val(model, val_loader, criterion, device)

    print(
        f"Epoch {epoch:02d} | Train Loss: {epoch_train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Val Pneumonia Recall: {val_recall*100:.2f}%"
    )

    history.append({
        "epoch": epoch,
        "train_loss": epoch_train_loss,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "val_pneumonia_recall": val_recall,
    })

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      torch.save(model.state_dict(), weights_path)
      print(f"--> Saved best model checkpoint to {weights_path} (Val Loss: {val_loss:.4f})")

  with open("results/training_history.json", "w") as f:
    json.dump({"config": cfg, "history": history, "best_val_loss": best_val_loss}, f, indent=2)
  print("[PneumoScan Train] Training history saved to results/training_history.json")


if __name__ == "__main__":
  main()
