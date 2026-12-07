import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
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
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False


def get_git_commit():
  try:
    return (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
        .decode("ascii")
        .strip()
    )
  except Exception:
    return "unknown"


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


class ChestXRayDataset(Dataset):

  def __init__(
      self,
      df,
      data_root=".",
      img_size=224,
      crop_margin=0.05,
      clahe_clip=2.0,
      is_train=False,
      mask_mode="none",
      mask_ring=0.10,
  ):
    self.df = df.reset_index(drop=True)
    self.data_root = data_root
    self.img_size = img_size
    self.crop_margin = crop_margin
    self.clahe_clip = clahe_clip
    self.is_train = is_train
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
      # Attempt fallback without data_root prefix if already relative/absolute
      if os.path.exists(rel_path):
        img = cv2.imread(rel_path, cv2.IMREAD_GRAYSCALE)
      if img is None:
        img = np.zeros((self.img_size, self.img_size), dtype=np.uint8)

    # 1. 5% border crop + CLAHE preprocessing
    h, w = img.shape
    top = int(h * self.crop_margin)
    bottom = int(h * (1.0 - self.crop_margin))
    left = int(w * self.crop_margin)
    right = int(w * (1.0 - self.crop_margin))
    if bottom > top and right > left:
      img = img[top:bottom, left:right]

    # 2. Contrast Enhancement
    if self.clahe_clip > 0:
      clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
      img = clahe.apply(img)
    img = cv2.resize(img, (self.img_size, self.img_size))

    # Apply spatial shortcut audit masking (after crop + CLAHE + resize to 224, on uint8)
    img = apply_mask(img, self.mask_mode, self.mask_ring)

    # 3. Train-time Augmentation
    if self.is_train and np.random.rand() > 0.5:
      img = cv2.flip(img, 1)

    # 4. Standard 3-channel normalization
    tensor = np.stack([img] * 3, axis=-1).astype(np.float32) / 255.0
    tensor = (tensor - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = torch.tensor(tensor, dtype=torch.float32).permute(2, 0, 1)

    return tensor, torch.tensor(row["label"], dtype=torch.long)


def evaluate_val(model, loader, criterion, device, use_amp=False):
  model.eval()
  total_loss = 0.0
  total_samples = 0
  all_probs = []
  all_targets = []
  all_preds = []

  with torch.no_grad():
    for imgs, labels in loader:
      imgs, labels = imgs.to(device), labels.to(device)
      with torch.cuda.amp.autocast(enabled=use_amp):
        outputs = model(imgs)
        loss = criterion(outputs, labels)

      total_loss += loss.item() * imgs.size(0)
      total_samples += labels.size(0)

      probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
      preds = torch.argmax(outputs, dim=1).cpu().numpy()

      all_probs.extend(probs)
      all_preds.extend(preds)
      all_targets.extend(labels.cpu().numpy())

  all_probs = np.array(all_probs)
  all_targets = np.array(all_targets)
  all_preds = np.array(all_preds)

  avg_loss = float(total_loss / total_samples) if total_samples > 0 else 0.0
  accuracy = (
      float((all_preds == all_targets).sum() / total_samples)
      if total_samples > 0
      else 0.0
  )

  # Check if both classes are present in validation set
  has_both = len(np.unique(all_targets)) > 1
  auc = float(roc_auc_score(all_targets, all_probs)) if has_both else 0.5

  # Class 1 = Pneumonia recall; Class 0 = Normal specificity
  p_mask = all_targets == 1
  n_mask = all_targets == 0
  recall = (
      float((all_preds[p_mask] == 1).sum() / p_mask.sum())
      if p_mask.sum() > 0
      else 0.0
  )
  specificity = (
      float((all_preds[n_mask] == 0).sum() / n_mask.sum())
      if n_mask.sum() > 0
      else 0.0
  )

  metrics = {
      "loss": round(avg_loss, 4),
      "accuracy": round(accuracy, 4),
      "auc": round(auc, 4),
      "recall": round(recall, 4),
      "specificity": round(specificity, 4),
  }
  return metrics


def train_epoch(
    model, loader, criterion, optimizer, scaler, device, use_amp, desc
):
  model.train()
  total_loss = 0.0
  total_samples = 0

  pbar = tqdm(loader, desc=desc, leave=False)
  for imgs, labels in pbar:
    imgs, labels = imgs.to(device), labels.to(device)
    optimizer.zero_grad()

    with torch.cuda.amp.autocast(enabled=use_amp):
      outputs = model(imgs)
      loss = criterion(outputs, labels)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    total_loss += loss.item() * imgs.size(0)
    total_samples += labels.size(0)
    pbar.set_postfix({"batch_loss": f"{loss.item():.4f}"})

  return total_loss / total_samples if total_samples > 0 else 0.0


def main():
  parser = argparse.ArgumentParser(
      description="Train PneumoScan DenseNet-121 with 2-stage transfer learning"
  )
  parser.add_argument("--config", type=str, default="configs/densenet121.yaml")
  parser.add_argument(
      "--device",
      type=str,
      default="auto",
      choices=["auto", "cuda", "cpu"],
      help="Compute device (auto, cuda, cpu)",
  )
  parser.add_argument(
      "--data_root",
      type=str,
      default=None,
      help="Root directory override for dataset images",
  )
  parser.add_argument(
      "--ckpt_dir",
      type=str,
      default=None,
      help="Directory to save checkpoints and metadata",
  )
  parser.add_argument(
      "--resume", action="store_true", help="Resume from last_densenet.pth"
  )
  parser.add_argument(
      "--smoke_test",
      action="store_true",
      help="Run fast smoke test (200 train, 100 val, 1 epoch)",
  )
  parser.add_argument(
      "--head_epochs",
      type=int,
      default=None,
      help="Override Stage 1 head epochs",
  )
  parser.add_argument(
      "--fine_tune_epochs",
      type=int,
      default=None,
      help="Override Stage 2 fine-tune epochs",
  )
  parser.add_argument(
      "--patience",
      type=int,
      default=None,
      help="Early stopping patience in epochs",
  )
  parser.add_argument(
      "--mask_mode",
      type=str,
      default="none",
      choices=["none", "border_only", "center_only"],
      help="Shortcut audit mask mode: none, border_only, center_only (default: none)",
  )
  parser.add_argument(
      "--mask_ring",
      type=float,
      default=0.10,
      help="Border ring thickness fraction (default: 0.10)",
  )
  parser.add_argument(
      "--model",
      type=str,
      default=None,
      help="Override model architecture (e.g. custom_cnn, efficientnet_b0, resnet50)",
  )
  parser.add_argument(
      "--loss",
      type=str,
      default="focal",
      choices=["focal", "weighted_bce", "ce"],
      help="Loss function: focal, weighted_bce, ce (default: focal)",
  )
  parser.add_argument(
      "--clahe",
      type=str,
      default="yes",
      choices=["yes", "no"],
      help="Apply CLAHE contrast enhancement: yes, no (default: yes)",
  )
  parser.add_argument(
      "--num_workers",
      type=int,
      default=None,
      help="DataLoader worker processes (default: from config or 0)",
  )
  args = parser.parse_args()

  with open(args.config, "r") as f:
    cfg = yaml.safe_load(f)

  # Resolve device
  if args.device == "auto":
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
  else:
    dev_str = args.device
  device = torch.device(dev_str)
  use_amp = device.type == "cuda"

  data_root = (
      args.data_root
      if args.data_root is not None
      else cfg["dataset"].get("data_root", ".")
  )
  ckpt_dir = (
      args.ckpt_dir
      if args.ckpt_dir is not None
      else cfg["model"].get("ckpt_dir", "models")
  )
  os.makedirs(ckpt_dir, exist_ok=True)
  os.makedirs("results", exist_ok=True)

  seed = cfg.get("seed", 42)
  set_seed(seed)

  print(f"[PneumoScan Train] Device: {device} (Mixed Precision AMP: {use_amp})")
  print(f"[PneumoScan Train] Data Root: {os.path.abspath(data_root)}")
  print(f"[PneumoScan Train] Checkpoint Directory: {os.path.abspath(ckpt_dir)}")
  print(f"[PneumoScan Train] Config: {args.config}")

  manifest_path = cfg["dataset"]["manifest_path"]
  if not os.path.exists(manifest_path):
    # Try relative to data_root
    alt_manifest = os.path.join(data_root, manifest_path)
    if os.path.exists(alt_manifest):
      manifest_path = alt_manifest
    else:
      raise FileNotFoundError(f"Manifest not found at {manifest_path}")

  df = pd.read_csv(manifest_path)
  train_df = df[df["split"] == "train"].copy()
  val_df = df[df["split"] == "val"].copy()

  if args.smoke_test:
    print(
        "[PneumoScan Train] --smoke_test enabled: subsetting to 200 train, 100"
        " val images"
    )
    train_df = train_df.head(200)
    val_df = val_df.head(100)

  print(
      f"[PneumoScan Train] Train split: {len(train_df)} images | Val split:"
      f" {len(val_df)} images"
  )
  print(
      "[PneumoScan Train] TEST SPLIT IS STRICTLY ISOLATED (Not loaded or"
      " touched)."
  )

  clahe_clip = cfg["dataset"]["clahe_clip"] if args.clahe == "yes" else 0.0
  train_ds = ChestXRayDataset(
      train_df,
      data_root=data_root,
      img_size=cfg["dataset"]["img_size"],
      crop_margin=cfg["dataset"]["crop_margin"],
      clahe_clip=clahe_clip,
      is_train=True,
      mask_mode=args.mask_mode,
      mask_ring=args.mask_ring,
  )
  val_ds = ChestXRayDataset(
      val_df,
      data_root=data_root,
      img_size=cfg["dataset"]["img_size"],
      crop_margin=cfg["dataset"]["crop_margin"],
      clahe_clip=clahe_clip,
      is_train=False,
      mask_mode=args.mask_mode,
      mask_ring=args.mask_ring,
  )

  batch_size = (
      cfg["training"]["batch_size"] if not args.smoke_test else min(16, len(train_df))
  )
  num_workers = (
      args.num_workers
      if args.num_workers is not None
      else int(cfg["training"].get("num_workers", 0))
  )
  dl_kwargs = {"num_workers": num_workers}
  if num_workers > 0:
    dl_kwargs["persistent_workers"] = True
    dl_kwargs["pin_memory"] = (device.type == "cuda")
  train_loader = DataLoader(
      train_ds, batch_size=batch_size, shuffle=True, **dl_kwargs
  )
  val_loader = DataLoader(
      val_ds, batch_size=batch_size, shuffle=False, **dl_kwargs
  )

  # Build Model Architecture
  model_name = args.model if args.model is not None else cfg["model"].get("name", "densenet121")
  num_classes = cfg["model"].get("num_classes", 2)
  pretrained = False if "custom" in model_name else cfg["model"].get("pretrained", True)
  model = create_model(
      model_name,
      pretrained=pretrained,
      num_classes=num_classes,
  )
  model.to(device)

  # Loss function configuration
  if args.loss == "focal":
    criterion = FocalLoss(
        alpha=cfg["training"]["focal_loss_alpha"],
        gamma=cfg["training"]["focal_loss_gamma"],
    )
  elif args.loss == "weighted_bce":
    n_neg = (train_df["label"] == 0).sum()
    n_pos = (train_df["label"] == 1).sum()
    w_neg = 1.0
    w_pos = float(n_neg) / float(n_pos)
    weight_tensor = torch.tensor([w_neg, w_pos], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    print(f"[PneumoScan Train] Using Weighted BCE/CE loss: Class 0 weight = 1.0, Class 1 weight = {w_pos:.4f}")
  else:
    criterion = nn.CrossEntropyLoss()

  scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

  # Checkpoint resolution: never overwrite best_densenet.pth when training other models!
  model_tag = model_name
  if args.mask_mode != "none":
    best_ckpt_path = os.path.join(ckpt_dir, f"best_{model_tag}_{args.mask_mode}.pth")
    best_meta_path = os.path.join(ckpt_dir, f"best_{model_tag}_{args.mask_mode}.json")
    last_ckpt_path = os.path.join(ckpt_dir, f"last_{model_tag}_{args.mask_mode}.pth")
  else:
    if cfg["model"].get("weights_path") and args.model is None:
      best_ckpt_path = cfg["model"]["weights_path"]
      best_meta_path = best_ckpt_path.replace(".pth", ".json")
    else:
      best_ckpt_path = os.path.join(ckpt_dir, f"best_{model_tag}.pth")
      best_meta_path = os.path.join(ckpt_dir, f"best_{model_tag}.json")
    last_ckpt_path = os.path.join(ckpt_dir, f"last_{model_tag}.pth")

  best_val_auc = -1.0
  best_val_loss = float("inf")
  start_stage = 1
  start_epoch = 1
  patience = (
      args.patience
      if args.patience is not None
      else cfg["training"].get("patience", 5)
  )
  epochs_without_improvement = 0

  # Resume capability
  if args.resume and os.path.exists(last_ckpt_path):
    print(
        f"[PneumoScan Train] --resume flag detected. Loading {last_ckpt_path}..."
    )
    checkpoint = torch.load(last_ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if "scaler_state_dict" in checkpoint and use_amp:
      scaler.load_state_dict(checkpoint["scaler_state_dict"])
    best_val_auc = checkpoint.get("best_val_auc", -1.0)
    best_val_loss = checkpoint.get("best_val_loss", float("inf"))
    start_epoch = checkpoint.get("epoch", 0) + 1
    start_stage = checkpoint.get("stage", 1)
    print(
        f"[PneumoScan Train] Resumed from epoch {start_epoch-1} (Best Val AUC:"
        f" {best_val_auc:.4f})"
    )

  head_epochs = (
      args.head_epochs
      if args.head_epochs is not None
      else cfg["training"].get("head_epochs", 2)
  )
  fine_tune_epochs = (
      args.fine_tune_epochs
      if args.fine_tune_epochs is not None
      else cfg["training"].get("fine_tune_epochs", 5)
  )

  if args.smoke_test:
    head_epochs = 1
    fine_tune_epochs = 0
    patience = 5

  # Helper function to save best checkpoint
  def save_best(epoch_num, stage_name, v_metrics):
    nonlocal best_val_auc, best_val_loss, epochs_without_improvement
    # Selection rule: Highest validation AUC; tie-break on validation loss
    is_better = (v_metrics["auc"] > best_val_auc + 1e-4) or (
        abs(v_metrics["auc"] - best_val_auc) <= 1e-4
        and v_metrics["loss"] < best_val_loss
    )

    if is_better:
      best_val_auc = v_metrics["auc"]
      best_val_loss = v_metrics["loss"]
      epochs_without_improvement = 0

      # Save state dict
      os.makedirs(os.path.dirname(best_ckpt_path) or ckpt_dir, exist_ok=True)
      torch.save(model.state_dict(), best_ckpt_path)

      # Save metadata
      meta = {
          "epoch": epoch_num,
          "stage": stage_name,
          "val_metrics": v_metrics,
          "mask_mode": args.mask_mode,
          "mask_ring": args.mask_ring,
          "seed": seed,
          "date": datetime.now().isoformat(),
          "git_commit": get_git_commit(),
          "config": cfg,
      }
      with open(best_meta_path, "w") as f_meta:
        json.dump(meta, f_meta, indent=2)

      print(
          f"--> [BEST CHECKPOINT SAVED] Epoch {epoch_num} ({stage_name}): Val"
          f" AUC = {v_metrics['auc']:.4f}, Val Loss = {v_metrics['loss']:.4f}"
      )
    else:
      epochs_without_improvement += 1
      print(
          f"    [No improvement for {epochs_without_improvement}/{patience}"
          f" epochs (Best Val AUC: {best_val_auc:.4f})]"
      )

  # Helper function to save last checkpoint
  def save_last(epoch_num, stage_name, optimizer_ref):
    last_state = {
        "epoch": epoch_num,
        "stage": stage_name,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer_ref.state_dict(),
        "scaler_state_dict": scaler.state_dict() if use_amp else None,
        "best_val_auc": best_val_auc,
        "best_val_loss": best_val_loss,
    }
    torch.save(last_state, last_ckpt_path)

  # -------------------------------------------------------------
  # STAGE 1: Frozen Backbone (Head-Only Training)
  # -------------------------------------------------------------
  if head_epochs > 0 and start_stage <= 1:
    print(
        f"\n=== STAGE 1: Training Classifier Head Only ({head_epochs} epochs)"
        " ==="
    )
    for name, param in model.named_parameters():
      # Freeze all backbone layers, train only classifier / head
      is_head = any(k in name.lower() for k in ["classifier", "fc", "head"])
      if is_head:
        param.requires_grad = True
      else:
        param.requires_grad = False

    head_optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(cfg["training"].get("head_lr", 1e-3)),
        weight_decay=float(cfg["training"].get("weight_decay", 1e-2)),
    )

    stage1_start = start_epoch if start_stage == 1 else 1
    for ep in range(stage1_start, head_epochs + 1):
      t_loss = train_epoch(
          model,
          train_loader,
          criterion,
          head_optimizer,
          scaler,
          device,
          use_amp,
          desc=f"Stage 1 Head [Epoch {ep}/{head_epochs}]",
      )
      v_metrics = evaluate_val(
          model, val_loader, criterion, device, use_amp=use_amp
      )
      print(
          f"[Stage 1 Epoch {ep:02d}] Train Loss: {t_loss:.4f} | Val Loss:"
          f" {v_metrics['loss']:.4f} | Val AUC: {v_metrics['auc']:.4f} | Val"
          f" Recall: {v_metrics['recall']*100:.1f}% | Val Spec:"
          f" {v_metrics['specificity']*100:.1f}%"
      )

      save_best(ep, "stage_1_head_only", v_metrics)
      save_last(ep, 1, head_optimizer)

  # -------------------------------------------------------------
  # STAGE 2: Full Backbone Fine-Tuning (End-to-End)
  # -------------------------------------------------------------
  if fine_tune_epochs > 0:
    print(
        f"\n=== STAGE 2: Fine-Tuning Entire Model ({fine_tune_epochs} epochs)"
        " ==="
    )
    for param in model.parameters():
      param.requires_grad = True

    fine_optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"].get("fine_tune_lr", 1e-4)),
        weight_decay=float(cfg["training"].get("weight_decay", 1e-2)),
    )

    stage2_start = (
        (start_epoch - head_epochs)
        if (start_stage == 2 and start_epoch > head_epochs)
        else 1
    )
    for ep in range(stage2_start, fine_tune_epochs + 1):
      overall_epoch = head_epochs + ep
      t_loss = train_epoch(
          model,
          train_loader,
          criterion,
          fine_optimizer,
          scaler,
          device,
          use_amp,
          desc=f"Stage 2 Fine-Tune [Epoch {ep}/{fine_tune_epochs}]",
      )
      v_metrics = evaluate_val(
          model, val_loader, criterion, device, use_amp=use_amp
      )
      print(
          f"[Stage 2 Epoch {ep:02d} (Overall {overall_epoch:02d})] Train Loss:"
          f" {t_loss:.4f} | Val Loss: {v_metrics['loss']:.4f} | Val AUC:"
          f" {v_metrics['auc']:.4f} | Val Recall:"
          f" {v_metrics['recall']*100:.1f}% | Val Spec:"
          f" {v_metrics['specificity']*100:.1f}%"
      )

      save_best(overall_epoch, "stage_2_fine_tune", v_metrics)
      save_last(overall_epoch, 2, fine_optimizer)

      if epochs_without_improvement >= patience:
        print(
            f"[EARLY STOPPING TRIGGERED] No validation AUC improvement for"
            f" {patience} consecutive epochs. Stopping Stage 2."
        )
        break

  print(
      f"\n[PneumoScan Train] Training complete. Best model checkpoint saved to:"
      f" {best_ckpt_path}"
  )
  if os.path.exists(best_meta_path):
    with open(best_meta_path, "r") as f_meta:
      print(
          f"[PneumoScan Train] Best Checkpoint Metadata:\n{json.dumps(json.load(f_meta), indent=2)}"
      )


if __name__ == "__main__":
  main()
