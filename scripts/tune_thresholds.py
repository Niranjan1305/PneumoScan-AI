import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
import timm
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.models import create_model, count_parameters


def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


def apply_mask(img, mask_mode="none", mask_ring=0.10):
  """Applies spatial masking on a single uint8 image (H, W).
  - 'none': returns unmodified image.
  - 'border_only': keeps only the outer ring of width (mask_ring * dimension); interior set to 0.
  - 'center_only': zeroes the outer ring of width (mask_ring * dimension); interior kept.
  """
  if mask_mode is None or mask_mode == "none":
    return img
  h, w = img.shape[:2]
  top = int(h * mask_ring)
  bottom = int(h * (1.0 - mask_ring))
  left = int(w * mask_ring)
  right = int(w * (1.0 - mask_ring))

  if mask_mode == "border_only":
    masked = img.copy()
    masked[top:bottom, left:right] = 0
    return masked
  elif mask_mode == "center_only":
    masked = np.zeros_like(img)
    masked[top:bottom, left:right] = img[top:bottom, left:right]
    return masked
  else:
    raise ValueError(f"Unknown mask_mode: {mask_mode}")


class ValDataset(Dataset):

  def __init__(self, df, data_root=".", img_size=224, crop_margin=0.05, clahe_clip=2.0, mask_mode="none", mask_ring=0.10):
    self.df = df.reset_index(drop=True)
    self.data_root = data_root
    self.img_size = img_size
    self.crop_margin = crop_margin
    self.clahe_clip = clahe_clip
    self.mask_mode = mask_mode
    self.mask_ring = mask_ring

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

    if self.clahe_clip > 0:
      clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
      img = clahe.apply(img)
    img = cv2.resize(img, (self.img_size, self.img_size))

    # Apply spatial shortcut audit masking (after crop + CLAHE + resize to 224, on uint8)
    img = apply_mask(img, self.mask_mode, self.mask_ring)

    tensor = np.stack([img] * 3, axis=-1).astype(np.float32) / 255.0
    tensor = (tensor - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = torch.tensor(tensor, dtype=torch.float32).permute(2, 0, 1)

    return tensor, torch.tensor(row["label"], dtype=torch.long)


def compute_binary_metrics_at_threshold(y_true, y_prob, threshold):
  y_pred = (y_prob >= threshold).astype(int)
  tp = int(np.sum((y_pred == 1) & (y_true == 1)))
  fn = int(np.sum((y_pred == 0) & (y_true == 1)))
  tn = int(np.sum((y_pred == 0) & (y_true == 0)))
  fp = int(np.sum((y_pred == 1) & (y_true == 0)))
  rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
  spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
  return round(rec, 4), round(spec, 4)


def derive_thresholds(val_labels, val_probs, target_recall=0.95, target_specificity=0.90):
  val_labels = np.asarray(val_labels)
  val_probs = np.asarray(val_probs)
  val_auc = float(roc_auc_score(val_labels, val_probs))
  fpr, tpr, thresholds = roc_curve(val_labels, val_probs)

  # 1. Solve for T_low to guarantee validation Sensitivity >= target_recall
  valid_recall_indices = np.where(tpr >= target_recall)[0]
  if len(valid_recall_indices) > 0:
    raw_t_low = float(thresholds[valid_recall_indices[0]])
  else:
    raw_t_low = 0.20

  # 2. Solve for T_high to guarantee validation Specificity >= target_specificity
  target_max_fpr = 1.0 - target_specificity
  valid_spec_indices = np.where(fpr <= target_max_fpr)[0]
  if len(valid_spec_indices) > 0:
    raw_t_high = float(thresholds[valid_spec_indices[-1]])
  else:
    raw_t_high = 0.80

  # Evaluate band relationship
  if raw_t_low < raw_t_high:
    band_empty = False
    t_low = round(raw_t_low, 4)
    t_high = round(raw_t_high, 4)
    uncertain_mask = (val_probs >= t_low) & (val_probs <= t_high)
    uncertain_pct = float((uncertain_mask.sum() / len(val_probs)) * 100.0)
  else:
    # Model meets both targets at one cutoff
    band_empty = True
    midpoint = round((raw_t_low + raw_t_high) / 2.0, 4)
    print("\n" + "=" * 78)
    print(f"ℹ️  [NOTICE] T_low ({raw_t_low:.4f}) >= T_high ({raw_t_high:.4f}): Dual-threshold band is empty.")
    print("   The model meets both sensitivity and specificity targets at a single cutoff.")
    print(f"   Setting both thresholds to midpoint: {midpoint:.4f} (band_empty: true)")
    print("=" * 78 + "\n")
    t_low = midpoint
    t_high = midpoint
    uncertain_pct = 0.0

  rec_at_low, spec_at_low = compute_binary_metrics_at_threshold(val_labels, val_probs, t_low)
  rec_at_high, spec_at_high = compute_binary_metrics_at_threshold(val_labels, val_probs, t_high)

  return {
      "val_samples_count": int(len(val_labels)),
      "val_roc_auc": round(val_auc, 4),
      "target_recall": target_recall,
      "target_specificity": target_specificity,
      "t_low": t_low,
      "t_high": t_high,
      "band_empty": band_empty,
      "val_recall_at_t_low": rec_at_low,
      "val_specificity_at_t_low": spec_at_low,
      "val_recall_at_t_high": rec_at_high,
      "val_specificity_at_t_high": spec_at_high,
      "val_uncertain_referral_percentage": round(uncertain_pct, 2),
  }


def tune_thresholds(config_path="configs/densenet121.yaml", data_root=".", ckpt_dir=None, mask_mode="none", mask_ring=0.10, clahe=None, num_workers=0):
  with open(config_path, "r") as f:
    cfg = yaml.safe_load(f)

  set_seed(cfg.get("seed", 42))
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  clahe_clip = 0.0 if clahe == "no" else (cfg["dataset"].get("clahe_clip", 2.0) or 2.0 if clahe == "yes" else cfg["dataset"].get("clahe_clip", 2.0))
  print(f"[PneumoScan Threshold Tuning] Using device: {device} | mask_mode: {mask_mode} (ring: {mask_ring}) | clahe_clip: {clahe_clip}")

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
      clahe_clip=clahe_clip,
      mask_mode=mask_mode,
      mask_ring=mask_ring,
  )
  dl_kwargs = {"num_workers": num_workers}
  if num_workers > 0:
    dl_kwargs["persistent_workers"] = True
  val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, **dl_kwargs)

  model_name = cfg["model"].get("name", "densenet121")
  num_classes = cfg["model"].get("num_classes", 2)

  if mask_mode != "none":
    if ckpt_dir is not None:
      weights_path = os.path.join(ckpt_dir, f"best_{model_name}_{mask_mode}.pth")
    else:
      weights_path = f"models/best_{model_name}_{mask_mode}.pth"
    output_path = f"results/audit_{mask_mode}_thresholds.json"
  else:
    if ckpt_dir is not None:
      weights_path = os.path.join(ckpt_dir, f"best_{model_name}.pth")
    else:
      weights_path = cfg["model"].get("weights_path", f"models/best_{model_name}.pth")
    output_path = cfg.get("threshold_tuning", {}).get("output_path", f"results/comparison/{model_name}_thresholds.json")

  if not os.path.exists(weights_path):
    print(f"[Notice] Custom weights not found at {weights_path}.")
    print("[Notice] Using ImageNet pretrained backbone for dry-run validation tuning.")
    pretrained = False if "custom" in model_name else True
    model = create_model(model_name, pretrained=pretrained, num_classes=num_classes)
  else:
    print(f"[PneumoScan Threshold Tuning] Loading trained checkpoint: {weights_path}")
    model = create_model(model_name, pretrained=False, num_classes=num_classes)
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

  target_recall = float(cfg["threshold_tuning"]["target_recall"])
  target_specificity = float(cfg["threshold_tuning"]["target_specificity"])

  tuning_result = derive_thresholds(
      val_labels,
      val_probs,
      target_recall=target_recall,
      target_specificity=target_specificity,
  )

  result = {
      "timestamp": datetime.now().isoformat(),
      "model_name": cfg["model"]["name"],
      "weights_path": weights_path,
      "mask_mode": mask_mode,
      "mask_ring": mask_ring,
      **tuning_result,
  }

  if "cohort" in val_df.columns:
    cohorts_dict = {}
    for cohort_name in sorted(val_df["cohort"].dropna().unique()):
      c_mask = (val_df["cohort"] == cohort_name).values
      c_labels = val_labels[c_mask]
      c_probs = val_probs[c_mask]
      if len(np.unique(c_labels)) > 1:
        print(f"[PneumoScan Threshold Tuning] Deriving cohort '{cohort_name}' cutoff on {int(c_mask.sum())} val samples...")
        cohorts_dict[str(cohort_name)] = derive_thresholds(
            c_labels,
            c_probs,
            target_recall=target_recall,
            target_specificity=target_specificity,
        )
    if cohorts_dict:
      result["cohorts"] = cohorts_dict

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
  parser.add_argument("--mask_mode", type=str, default="none", choices=["none", "border_only", "center_only"])
  parser.add_argument("--mask_ring", type=float, default=0.10)
  parser.add_argument("--clahe", type=str, default=None, choices=["yes", "no"], help="Override CLAHE preprocessing: yes or no")
  parser.add_argument("--num_workers", type=int, default=0)
  args = parser.parse_args()
  tune_thresholds(
      args.config,
      data_root=args.data_root,
      ckpt_dir=args.ckpt_dir,
      mask_mode=args.mask_mode,
      mask_ring=args.mask_ring,
      clahe=args.clahe,
      num_workers=args.num_workers,
  )
