import argparse
from datetime import datetime
import json
import os
import random
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import yaml


def set_seed(seed=42):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


class TestDataset(Dataset):

  def __init__(self, df, img_size=224, crop_margin=0.05, clahe_clip=2.0):
    self.df = df.reset_index(drop=True)
    self.img_size = img_size
    self.crop_margin = crop_margin
    self.clahe_clip = clahe_clip

  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    row = self.df.iloc[idx]
    img = cv2.imread(row["filepath"], cv2.IMREAD_GRAYSCALE)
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


def compute_metrics(y_true, y_prob, threshold=0.5):
  y_pred = (y_prob >= threshold).astype(int)
  cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
  tn, fp, fn, tp = cm.ravel()

  has_both = len(np.unique(y_true)) > 1
  auc = float(roc_auc_score(y_true, y_prob)) if has_both else np.nan

  recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
  specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
  precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
  f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

  return {
      "recall": recall,
      "specificity": specificity,
      "precision": precision,
      "f1": f1,
      "auc": auc if not np.isnan(auc) else None,
      "confusion_matrix": {
          "true_negatives": int(tn),
          "false_positives": int(fp),
          "false_negatives": int(fn),
          "true_positives": int(tp),
      },
  }


def patient_level_bootstrap(test_df, y_prob, n_bootstraps=1000, seed=42, threshold=0.5):
  rng = np.random.RandomState(seed)

  patient_groups = test_df.groupby("patient_id").indices
  unique_patients = np.array(list(patient_groups.keys()))
  n_patients = len(unique_patients)
  y_true_all = test_df["label"].values

  boot_store = {"recall": [], "specificity": [], "precision": [], "f1": [], "auc": []}

  for _ in range(n_bootstraps):
    sampled_patients = rng.choice(unique_patients, size=n_patients, replace=True)
    sampled_indices = np.concatenate([patient_groups[pid] for pid in sampled_patients])

    y_true_b = y_true_all[sampled_indices]
    y_prob_b = y_prob[sampled_indices]

    if len(np.unique(y_true_b)) < 2:
      continue

    m = compute_metrics(y_true_b, y_prob_b, threshold=threshold)
    for k in boot_store:
      if m[k] is not None:
        boot_store[k].append(m[k])

  ci_results = {}
  for k in boot_store:
    vals = np.array(boot_store[k])
    if len(vals) > 0:
      ci_results[k] = {
          "ci_95_lower": float(np.percentile(vals, 2.5)),
          "ci_95_upper": float(np.percentile(vals, 97.5)),
          "valid_replicates": len(vals),
      }
    else:
      ci_results[k] = {"ci_95_lower": None, "ci_95_upper": None, "valid_replicates": 0}

  return ci_results


def run_evaluation(config_path="configs/densenet121.yaml", output_json="results/densenet121_test.json"):
  with open(config_path, "r") as f:
    cfg = yaml.safe_load(f)

  seed = cfg.get("seed", 42)
  set_seed(seed)
  device = torch.device("cpu")
  print(f"[PneumoScan Evaluate] Evaluating on device: {device}")

  manifest_path = cfg["dataset"]["manifest_path"]
  df = pd.read_csv(manifest_path)
  test_df = df[df["split"] == "test"].reset_index(drop=True)
  print(f"[PneumoScan Evaluate] Loaded test split: {len(test_df)} images across {test_df['patient_id'].nunique()} unique patients")

  weights_path = cfg["model"].get("weights_path", "models/best_densenet.pth")
  model_name = cfg["model"].get("name", "densenet121")
  num_classes = cfg["model"].get("num_classes", 2)

  has_custom_weights = os.path.exists(weights_path)
  if has_custom_weights:
    print(f"[PneumoScan Evaluate] Loading trained checkpoint from: {weights_path}")
    checkpoint_status = f"Trained checkpoint loaded from {weights_path}"
    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(weights_path, map_location=device))
  else:
    print(f"[PneumoScan Evaluate] WARNING: Checkpoint '{weights_path}' does NOT exist.")
    print("[PneumoScan Evaluate] Loading ImageNet-pretrained DenseNet-121 baseline with default 2-class head (as app/engine.py does).")
    checkpoint_status = "Untrained baseline (ImageNet pretrained backbone with random 2-class head)"
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)

  model.to(device)
  model.eval()

  test_ds = TestDataset(
      test_df,
      img_size=cfg["dataset"]["img_size"],
      crop_margin=cfg["dataset"]["crop_margin"],
      clahe_clip=cfg["dataset"]["clahe_clip"],
  )
  test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

  all_probs = []
  all_labels = []

  print("[PneumoScan Evaluate] Computing predictions across test set...")
  with torch.no_grad():
    for imgs, labels in tqdm(test_loader, desc="Testing"):
      imgs = imgs.to(device)
      outputs = model(imgs)
      probs = F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
      all_probs.extend(probs)
      all_labels.extend(labels.numpy())

  all_probs = np.array(all_probs)
  all_labels = np.array(all_labels)

  # 1. Point estimates
  point_metrics = compute_metrics(all_labels, all_probs, threshold=0.5)

  # 2. Patient-level bootstrap (1,000 resamples)
  print(f"[PneumoScan Evaluate] Running 1,000 patient-level bootstrap resamples (seed={seed})...")
  bootstrap_ci = patient_level_bootstrap(test_df, all_probs, n_bootstraps=1000, seed=seed, threshold=0.5)

  # 3. Assemble JSON output
  out_data = {
      "timestamp": datetime.now().isoformat(),
      "config_file": config_path,
      "checkpoint_status": checkpoint_status,
      "weights_path": weights_path if has_custom_weights else None,
      "test_samples_count": len(test_df),
      "test_unique_patients_count": int(test_df["patient_id"].nunique()),
      "test_ground_truth_distribution": {
          "pneumonia": int((all_labels == 1).sum()),
          "normal": int((all_labels == 0).sum()),
      },
      "evaluation_threshold": 0.5,
      "point_metrics": {
          "recall": round(point_metrics["recall"], 4),
          "specificity": round(point_metrics["specificity"], 4),
          "precision": round(point_metrics["precision"], 4),
          "f1": round(point_metrics["f1"], 4),
          "auc": round(point_metrics["auc"], 4) if point_metrics["auc"] is not None else None,
      },
      "bootstrap_95_ci_by_patient": {
          "bootstrap_replicates": 1000,
          "recall": {
              "point_estimate": round(point_metrics["recall"], 4),
              "ci_95_lower": round(bootstrap_ci["recall"]["ci_95_lower"], 4),
              "ci_95_upper": round(bootstrap_ci["recall"]["ci_95_upper"], 4),
          },
          "specificity": {
              "point_estimate": round(point_metrics["specificity"], 4),
              "ci_95_lower": round(bootstrap_ci["specificity"]["ci_95_lower"], 4),
              "ci_95_upper": round(bootstrap_ci["specificity"]["ci_95_upper"], 4),
          },
          "precision": {
              "point_estimate": round(point_metrics["precision"], 4),
              "ci_95_lower": round(bootstrap_ci["precision"]["ci_95_lower"], 4),
              "ci_95_upper": round(bootstrap_ci["precision"]["ci_95_upper"], 4),
          },
          "f1": {
              "point_estimate": round(point_metrics["f1"], 4),
              "ci_95_lower": round(bootstrap_ci["f1"]["ci_95_lower"], 4),
              "ci_95_upper": round(bootstrap_ci["f1"]["ci_95_upper"], 4),
          },
          "auc": {
              "point_estimate": round(point_metrics["auc"], 4) if point_metrics["auc"] is not None else None,
              "ci_95_lower": round(bootstrap_ci["auc"]["ci_95_lower"], 4),
              "ci_95_upper": round(bootstrap_ci["auc"]["ci_95_upper"], 4),
          },
      },
      "confusion_matrix": point_metrics["confusion_matrix"],
  }

  os.makedirs(os.path.dirname(output_json), exist_ok=True)
  with open(output_json, "w") as f:
    json.dump(out_data, f, indent=2)

  print(f"\n[PneumoScan Evaluate] Results successfully saved to: {output_json}")

  # 4. Print clean Markdown Table
  print("\n" + "=" * 70)
  print(f"PNEUMOSCAN AI: TEST SPLIT EVALUATION (DenseNet-121)")
  print(f"Checkpoint: {checkpoint_status}")
  print(f"Evaluated on {len(test_df)} images ({test_df['patient_id'].nunique()} patients)")
  print("=" * 70)
  print(f"{'Metric':<20} | {'Point Estimate':<15} | {'95% Patient Bootstrap CI':<25}")
  print("-" * 70)
  for m_name in ["recall", "specificity", "precision", "f1", "auc"]:
    pt = out_data["bootstrap_95_ci_by_patient"][m_name]["point_estimate"]
    lo = out_data["bootstrap_95_ci_by_patient"][m_name]["ci_95_lower"]
    hi = out_data["bootstrap_95_ci_by_patient"][m_name]["ci_95_upper"]
    pt_str = f"{pt:.4f}" if pt is not None else "N/A"
    ci_str = f"[{lo:.4f}, {hi:.4f}]" if lo is not None else "N/A"
    print(f"{m_name.capitalize():<20} | {pt_str:<15} | {ci_str:<25}")
  print("-" * 70)
  cm = point_metrics["confusion_matrix"]
  print(f"Confusion Matrix: TN={cm['true_negatives']}, FP={cm['false_positives']}, FN={cm['false_negatives']}, TP={cm['true_positives']}")
  print("=" * 70 + "\n")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--config", type=str, default="configs/densenet121.yaml")
  parser.add_argument("--output", type=str, default="results/densenet121_test.json")
  args = parser.parse_args()
  run_evaluation(args.config, args.output)
