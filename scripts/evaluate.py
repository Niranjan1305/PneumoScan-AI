import argparse
from datetime import datetime
import json
import os
import random
import time
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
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


def evaluate_test(config_path="configs/densenet121.yaml"):
  with open(config_path, "r") as f:
    cfg = yaml.safe_load(f)

  set_seed(cfg.get("seed", 42))
  device = torch.device("cpu")  # Benchmarking strictly on CPU as per deployment specification
  print(f"[PneumoScan Evaluation] Evaluating test split strictly on: {device}")

  manifest_path = cfg["dataset"]["manifest_path"]
  df = pd.read_csv(manifest_path)
  test_df = df[df["split"] == "test"].reset_index(drop=True)
  print(f"[PneumoScan Evaluation] Test split size: {len(test_df)} samples")

  test_ds = TestDataset(
      test_df,
      img_size=cfg["dataset"]["img_size"],
      crop_margin=cfg["dataset"]["crop_margin"],
      clahe_clip=cfg["dataset"]["clahe_clip"],
  )
  # Batch size 1 to measure true per-image CPU inference latency
  test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

  weights_path = cfg["model"]["weights_path"]
  if not os.path.exists(weights_path):
    print(f"[Notice] Custom weights not found at {weights_path}.")
    print("[Notice] Using ImageNet pretrained backbone for dry-run test evaluation.")
    model = timm.create_model(cfg["model"]["name"], pretrained=True, num_classes=cfg["model"]["num_classes"])
  else:
    print(f"[PneumoScan Evaluation] Loading trained checkpoint: {weights_path}")
    model = timm.create_model(cfg["model"]["name"], pretrained=False, num_classes=cfg["model"]["num_classes"])
    model.load_state_dict(torch.load(weights_path, map_location=device))
  model.to(device)
  model.eval()

  # Load tuned thresholds from results/thresholds.json
  thresholds_path = cfg["threshold_tuning"]["output_path"]
  if os.path.exists(thresholds_path):
    with open(thresholds_path, "r") as f:
      thresh_data = json.load(f)
      t_low = float(thresh_data["t_low"])
      t_high = float(thresh_data["t_high"])
      print(f"[PneumoScan Evaluation] Loaded thresholds from {thresholds_path}: T_low={t_low}, T_high={t_high}")
  else:
    t_low = 0.25
    t_high = 0.75
    print(f"[Warning] {thresholds_path} not found. Using fallback thresholds: T_low={t_low}, T_high={t_high}")

  test_probs = []
  test_labels = []
  latencies_ms = []

  with torch.no_grad():
    for imgs, labels in test_loader:
      imgs = imgs.to(device)
      t_start = time.perf_counter()
      outputs = model(imgs)
      t_end = time.perf_counter()
      latencies_ms.append((t_end - t_start) * 1000.0)

      probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()[0]
      test_probs.append(float(probs))
      test_labels.append(int(labels.numpy()[0]))

  test_probs = np.array(test_probs)
  test_labels = np.array(test_labels)

  # Binary metrics at default 0.5 threshold
  binary_preds = (test_probs >= 0.5).astype(int)
  cm_default = confusion_matrix(test_labels, binary_preds)
  tn, fp, fn, tp = cm_default.ravel()

  auc = float(roc_auc_score(test_labels, test_probs))
  recall = float(recall_score(test_labels, binary_preds))  # Sensitivity
  specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
  precision = float(precision_score(test_labels, binary_preds))
  f1 = float(f1_score(test_labels, binary_preds))
  accuracy = float((tp + tn) / len(test_labels))

  # Three-tier triage evaluation at [T_low, T_high]
  # Band 1: p < T_low -> Normal
  # Band 2: T_low <= p <= T_high -> Uncertain / Refer
  # Band 3: p > T_high -> Pneumonia Detected
  triage_normal = test_probs < t_low
  triage_pneumonia = test_probs > t_high
  triage_uncertain = (test_probs >= t_low) & (test_probs <= t_high)

  # High-confidence precision/specificity
  tp_triaged = (test_labels[triage_pneumonia] == 1).sum()
  fp_triaged = (test_labels[triage_pneumonia] == 0).sum()
  triaged_pneumonia_precision = float(tp_triaged / len(test_labels[triage_pneumonia])) if triage_pneumonia.sum() > 0 else 0.0

  tn_triaged = (test_labels[triage_normal] == 0).sum()
  fn_triaged = (test_labels[triage_normal] == 1).sum()
  triaged_normal_npv = float(tn_triaged / len(test_labels[triage_normal])) if triage_normal.sum() > 0 else 0.0

  uncertain_count = int(triage_uncertain.sum())
  uncertain_pct = float((uncertain_count / len(test_labels)) * 100.0)

  # Latency metrics
  latencies_ms = np.array(latencies_ms)
  mean_latency = float(np.mean(latencies_ms))
  p95_latency = float(np.percentile(latencies_ms, 95))
  min_latency = float(np.min(latencies_ms))
  max_latency = float(np.max(latencies_ms))
  fps = float(1000.0 / mean_latency) if mean_latency > 0 else 0.0

  # Assemble results
  metrics_output = {
      "timestamp": datetime.now().isoformat(),
      "model_name": cfg["model"]["name"],
      "weights_path": weights_path,
      "test_samples_total": len(test_labels),
      "test_pneumonia_cases": int((test_labels == 1).sum()),
      "test_normal_cases": int((test_labels == 0).sum()),
      "binary_metrics_at_0_5": {
          "accuracy": round(accuracy, 4),
          "roc_auc": round(auc, 4),
          "sensitivity_recall": round(recall, 4),
          "specificity": round(specificity, 4),
          "precision": round(precision, 4),
          "f1_score": round(f1, 4),
      },
      "confusion_matrix_at_0_5": {
          "true_negatives": int(tn),
          "false_positives": int(fp),
          "false_negatives": int(fn),
          "true_positives": int(tp),
      },
      "three_tier_triage": {
          "t_low": round(t_low, 4),
          "t_high": round(t_high, 4),
          "normal_tier_count": int(triage_normal.sum()),
          "normal_tier_negative_predictive_value": round(triaged_normal_npv, 4),
          "pneumonia_tier_count": int(triage_pneumonia.sum()),
          "pneumonia_tier_precision": round(triaged_pneumonia_precision, 4),
          "uncertain_referral_count": uncertain_count,
          "uncertain_referral_percentage": round(uncertain_pct, 2),
      },
      "cpu_latency_benchmark_ms": {
          "device": "CPU",
          "mean_ms": round(mean_latency, 2),
          "p95_ms": round(p95_latency, 2),
          "min_ms": round(min_latency, 2),
          "max_ms": round(max_latency, 2),
          "throughput_fps": round(fps, 1),
      },
  }

  os.makedirs("results", exist_ok=True)
  test_metrics_path = cfg["evaluation"]["test_metrics_path"]
  with open(test_metrics_path, "w") as f:
    json.dump(metrics_output, f, indent=2)

  cm_output_path = cfg["evaluation"]["confusion_matrix_path"]
  with open(cm_output_path, "w") as f:
    json.dump(metrics_output["confusion_matrix_at_0_5"], f, indent=2)

  latency_output_path = cfg["evaluation"]["latency_benchmark_path"]
  with open(latency_output_path, "w") as f:
    json.dump(metrics_output["cpu_latency_benchmark_ms"], f, indent=2)

  print("\n================ TEST SPLIT EVALUATION RESULTS ================")
  print(json.dumps(metrics_output, indent=2))
  print(f"\n[Saved] Test metrics saved to: {test_metrics_path}")
  print(f"[Saved] Confusion matrix saved to: {cm_output_path}")
  print(f"[Saved] Latency benchmark saved to: {latency_output_path}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--config", type=str, default="configs/densenet121.yaml")
  args = parser.parse_args()
  evaluate_test(args.config)
