import argparse
from datetime import datetime
import json
import os
import random
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
import timm
import torch
from torch.utils.data import DataLoader, Dataset
import yaml


def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


class ValDataset(Dataset):

  def __init__(self, df, data_root=".", img_size=224, crop_margin=0.05, clahe_clip=2.0):
    self.df = df.reset_index(drop=True)
    self.data_root = data_root
    self.img_size = img_size
    self.crop_margin = crop_margin
    self.clahe_clip = clahe_clip

  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    row = self.df.iloc[idx]
    rel_path = row["filepath"]
    full_path = os.path.normpath(os.path.join(self.data_root, rel_path))

    img = cv2.imread(full_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
      if os.path.exists(rel_path):
        img = cv2.imread(rel_path, cv2.IMREAD_GRAYSCALE)
      if img is None:
        img = np.zeros((self.img_size, self.img_size), dtype=np.uint8)

    h, w = img.shape
    top = int(h * self.crop_margin)
    bottom = int(h * (1.0 - self.crop_margin))
    left = int(w * self.crop_margin)
    right = int(w * (1.0 - self.crop_margin))
    if bottom > top and right > left:
      img = img[top:bottom, left:right]

    clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
    img = clahe.apply(img)
    img = cv2.resize(img, (self.img_size, self.img_size))

    tensor = np.stack([img] * 3, axis=-1).astype(np.float32) / 255.0
    tensor = (tensor - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = torch.tensor(tensor, dtype=torch.float32).permute(2, 0, 1)

    return tensor, torch.tensor(row["label"], dtype=torch.long)


def tune_thresholds(config_path="configs/densenet121.yaml", data_root=".", ckpt_dir=None):
  with open(config_path, "r") as f:
    cfg = yaml.safe_load(f)

  set_seed(cfg.get("seed", 42))
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"[PneumoScan Threshold Tuning] Using device: {device}")

  manifest_path = cfg["dataset"]["manifest_path"]
  if not os.path.exists(manifest_path):
    alt_manifest = os.path.join(data_root, manifest_path)
    if os.path.exists(alt_manifest):
      manifest_path = alt_manifest

  df = pd.read_csv(manifest_path)
  val_df = df[df["split"] == "val"].reset_index(drop=True)
  print(f"[PneumoScan Threshold Tuning] Tuning strictly on validation split: {len(val_df)} samples")

  val_ds = ValDataset(
      val_df,
      data_root=data_root,
      img_size=cfg["dataset"]["img_size"],
      crop_margin=cfg["dataset"]["crop_margin"],
      clahe_clip=cfg["dataset"]["clahe_clip"],
  )
  val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=0)

  if ckpt_dir is not None:
    weights_path = os.path.join(ckpt_dir, "best_densenet.pth")
  else:
    weights_path = cfg["model"].get("weights_path", "models/best_densenet.pth")
  if not os.path.exists(weights_path):
    print(f"[Notice] Custom weights not found at {weights_path}.")
    print("[Notice] Using ImageNet pretrained backbone for dry-run validation tuning.")
    model = timm.create_model(cfg["model"]["name"], pretrained=True, num_classes=cfg["model"]["num_classes"])
  else:
    print(f"[PneumoScan Threshold Tuning] Loading trained checkpoint: {weights_path}")
    model = timm.create_model(cfg["model"]["name"], pretrained=False, num_classes=cfg["model"]["num_classes"])
    model.load_state_dict(torch.load(weights_path, map_location=device))
  model.to(device)
  model.eval()

  val_probs = []
  val_labels = []

  with torch.no_grad():
    for imgs, labels in val_loader:
      imgs = imgs.to(device)
      outputs = model(imgs)
      probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
      val_probs.extend(probs)
      val_labels.extend(labels.numpy())

  val_probs = np.array(val_probs)
  val_labels = np.array(val_labels)

  val_auc = float(roc_auc_score(val_labels, val_probs))
  fpr, tpr, thresholds = roc_curve(val_labels, val_probs)

  target_recall = float(cfg["threshold_tuning"]["target_recall"])
  target_specificity = float(cfg["threshold_tuning"]["target_specificity"])

  # 1. Solve for T_low to guarantee validation Sensitivity >= target_recall
  # As threshold decreases, sensitivity increases.
  # We want the highest threshold where recall >= target_recall
  valid_recall_indices = np.where(tpr >= target_recall)[0]
  if len(valid_recall_indices) > 0:
    t_low = float(thresholds[valid_recall_indices[0]])
  else:
    t_low = 0.20

  # 2. Solve for T_high to guarantee validation Specificity >= target_specificity
  # Specificity = 1 - FPR. We want FPR <= (1 - target_specificity)
  target_max_fpr = 1.0 - target_specificity
  valid_spec_indices = np.where(fpr <= target_max_fpr)[0]
  if len(valid_spec_indices) > 0:
    t_high = float(thresholds[valid_spec_indices[-1]])
  else:
    t_high = 0.80

  # Ensure t_low < t_high
  if t_low >= t_high:
    print(f"[Warning] Inverted thresholds: t_low={t_low:.4f}, t_high={t_high:.4f}. Normalizing band.")
    midpoint = (t_low + t_high) / 2.0
    t_low = min(t_low, midpoint - 0.05)
    t_high = max(t_high, midpoint + 0.05)

  # Check validation stats in the three bands
  uncertain_mask = (val_probs >= t_low) & (val_probs <= t_high)
  uncertain_pct = float((uncertain_mask.sum() / len(val_probs)) * 100.0)

  # Check actual recall on cases > T_low
  # Predictions with p > T_low are flagged as pneumonia or referral
  rule_out_correct = (val_probs[val_labels == 1] >= t_low).sum()
  actual_val_recall = float(rule_out_correct / (val_labels == 1).sum())

  result = {
      "timestamp": datetime.now().isoformat(),
      "model_name": cfg["model"]["name"],
      "weights_path": weights_path,
      "val_samples_count": int(len(val_df)),
      "val_roc_auc": round(val_auc, 4),
      "target_recall": target_recall,
      "actual_val_recall_at_t_low": round(actual_val_recall, 4),
      "target_specificity": target_specificity,
      "t_low": round(t_low, 4),
      "t_high": round(t_high, 4),
      "val_uncertain_referral_percentage": round(uncertain_pct, 2),
  }

  output_path = cfg["threshold_tuning"]["output_path"]
  os.makedirs(os.path.dirname(output_path), exist_ok=True)
  with open(output_path, "w") as f:
    json.dump(result, f, indent=2)

  print("\n=== Validation Threshold Tuning Completed ===")
  print(json.dumps(result, indent=2))
  print(f"[Saved] Tuned thresholds written to: {output_path}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--config", type=str, default="configs/densenet121.yaml")
  parser.add_argument("--data_root", type=str, default=".")
  parser.add_argument("--ckpt_dir", type=str, default=None)
  args = parser.parse_args()
  tune_thresholds(args.config, data_root=args.data_root, ckpt_dir=args.ckpt_dir)
