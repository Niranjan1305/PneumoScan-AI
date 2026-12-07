import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class EvalLogitDataset(Dataset):
  """Deterministic evaluation dataset matching V2 unified preprocessing (5% border crop + CLAHE + 224x224)."""

  def __init__(self, df: pd.DataFrame, img_size: int = 224, crop_margin: float = 0.05, clahe_clip: float = 2.0):
    self.df = df.reset_index(drop=True)
    self.img_size = img_size
    self.crop_margin = crop_margin
    self.clahe_clip = clahe_clip
    self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

  def __len__(self) -> int:
    return len(self.df)

  def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
    row = self.df.iloc[idx]
    img = cv2.imread(row["filepath"], cv2.IMREAD_GRAYSCALE)
    if img is None:
      raise FileNotFoundError(f"Unable to read image: {row['filepath']}")

    h, w = img.shape[:2]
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
    tensor = np.stack([img] * 3, axis=-1).astype(np.float32) / 255.0
    tensor = (tensor - self.mean) / self.std
    tensor = torch.from_numpy(tensor).permute(2, 0, 1)
    return tensor, int(row["label"])


@torch.no_grad()
def extract_logits(
    model: nn.Module,
    df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 4,
    desc: str = "Extracting logits",
) -> Tuple[np.ndarray, np.ndarray]:
  dataset = EvalLogitDataset(df)
  loader = DataLoader(
      dataset,
      batch_size=batch_size,
      shuffle=False,
      num_workers=num_workers,
      pin_memory=(device.type == "cuda"),
  )
  all_logits: List[np.ndarray] = []
  all_labels: List[np.ndarray] = []
  for x, y in tqdm(loader, desc=desc, ncols=95):
    x = x.to(device, non_blocking=True)
    logits = model(x)
    all_logits.append(logits.cpu().numpy())
    all_labels.append(y.numpy())
  return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def fit_temperature_lbfgs(logits_np: np.ndarray, labels_np: np.ndarray) -> Dict[str, float]:
  """Fits scalar Temperature T > 0 by minimizing NLL on validation logits via L-BFGS."""
  logits_t = torch.tensor(logits_np, dtype=torch.float64)
  labels_t = torch.tensor(labels_np, dtype=torch.long)

  nll_before = float(F.cross_entropy(logits_t, labels_t).item())

  # Parameterize log_T so T = exp(log_T) is smoothly positive
  log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float64))
  optimizer = torch.optim.LBFGS(
      [log_temp],
      lr=0.1,
      max_iter=100,
      tolerance_grad=1e-9,
      tolerance_change=1e-9,
      line_search_fn="strong_wolfe",
  )

  def eval_loss():
    optimizer.zero_grad()
    temp = torch.exp(log_temp)
    loss = F.cross_entropy(logits_t / temp, labels_t)
    loss.backward()
    return loss

  # Multiple L-BFGS steps guarantee full convergence
  for _ in range(10):
    optimizer.step(eval_loss)

  with torch.no_grad():
    temp_val = float(torch.exp(log_temp).item())
    nll_after = float(F.cross_entropy(logits_t / temp_val, labels_t).item())

  return {
      "temperature": round(temp_val, 6),
      "val_nll_before": round(nll_before, 6),
      "val_nll_after": round(nll_after, 6),
      "val_nll_reduction": round(nll_before - nll_after, 6),
  }


def logits_to_positive_probs(logits_np: np.ndarray, temperature: float = 1.0) -> np.ndarray:
  scaled = logits_np.astype(np.float64) / float(temperature)
  scaled -= np.max(scaled, axis=1, keepdims=True)
  exps = np.exp(scaled)
  probs = exps / np.sum(exps, axis=1, keepdims=True)
  return probs[:, 1]


def map_threshold_for_temperature(uncal_threshold: float, temperature: float) -> float:
  """Maps an uncalibrated binary threshold c into exact calibrated equivalent sigmoid(logit(c)/T)."""
  c = min(max(float(uncal_threshold), 1e-7), 1.0 - 1e-7)
  logit_c = math.log(c / (1.0 - c))
  scaled_logit = logit_c / float(temperature)
  return float(1.0 / (1.0 + math.exp(-scaled_logit)))


def compute_ece_and_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> Dict[str, Any]:
  """Computes Expected Calibration Error (ECE) over 15 equal-width bins in [0, 1]."""
  y_true = np.asarray(y_true, dtype=np.float64)
  y_prob = np.asarray(y_prob, dtype=np.float64)
  edges = np.linspace(0.0, 1.0, n_bins + 1)

  ece = 0.0
  n = len(y_true)
  bins_info: List[Dict[str, Any]] = []

  for b in range(n_bins):
    low, high = float(edges[b]), float(edges[b + 1])
    if b == 0:
      mask = (y_prob >= low) & (y_prob <= high)
    else:
      mask = (y_prob > low) & (y_prob <= high)
    count = int(np.sum(mask))
    if count > 0:
      mean_conf = float(np.mean(y_prob[mask]))
      mean_acc = float(np.mean(y_true[mask]))
      ece += (count / n) * abs(mean_acc - mean_conf)
    else:
      mean_conf = None
      mean_acc = None
    bins_info.append({
        "bin_low": round(low, 4),
        "bin_high": round(high, 4),
        "count": count,
        "mean_pred_prob": round(mean_conf, 6) if mean_conf is not None else None,
        "observed_pos_rate": round(mean_acc, 6) if mean_acc is not None else None,
    })

  brier = float(brier_score_loss(y_true.astype(int), y_prob))
  eps = 1e-12
  p_clip = np.clip(y_prob, eps, 1.0 - eps)
  nll = float(-np.mean(y_true * np.log(p_clip) + (1.0 - y_true) * np.log(1.0 - p_clip)))

  return {
      "n": int(n),
      "n_bins": n_bins,
      "ece": round(ece, 6),
      "brier_score": round(brier, 6),
      "nll": round(nll, 6),
      "bins": bins_info,
  }


def summarize_before_after(y_true: np.ndarray, p_before: np.ndarray, p_after: np.ndarray, label: str) -> Dict[str, Any]:
  before = compute_ece_and_bins(y_true, p_before, n_bins=15)
  after = compute_ece_and_bins(y_true, p_after, n_bins=15)
  return {
      "cohort": label,
      "samples_count": int(len(y_true)),
      "before_calibration": {k: v for k, v in before.items() if k != "bins"},
      "after_calibration": {k: v for k, v in after.items() if k != "bins"},
      "ece_delta": round(after["ece"] - before["ece"], 6),
      "brier_delta": round(after["brier_score"] - before["brier_score"], 6),
      "nll_delta": round(after["nll"] - before["nll"], 6),
      "before_bins": before["bins"],
      "after_bins": after["bins"],
  }


def compute_subgroup_metrics(
    y_true: np.ndarray,
    p_cal: np.ndarray,
    cutoff: float,
) -> Dict[str, Any]:
  """Computes AUC, Recall, Specificity, FPR, F1, ECE, and Brier for a subgroup slice."""
  y_true = np.asarray(y_true, dtype=int)
  p_cal = np.asarray(p_cal, dtype=np.float64)
  y_pred = (p_cal >= cutoff).astype(int)

  has_both = len(np.unique(y_true)) > 1
  auc = float(roc_auc_score(y_true, p_cal)) if has_both else None

  cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
  tn, fp, fn, tp = [int(x) for x in cm.ravel()]
  recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
  specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
  fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else None
  precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
  f1 = (
      float(2 * precision * recall / (precision + recall))
      if (precision is not None and recall is not None and (precision + recall) > 0)
      else None
  )

  cal = compute_ece_and_bins(y_true, p_cal, n_bins=15)
  return {
      "n": int(len(y_true)),
      "pneumonia_cases": int(np.sum(y_true == 1)),
      "normal_cases": int(np.sum(y_true == 0)),
      "operating_cutoff": round(float(cutoff), 4),
      "roc_auc": round(auc, 4) if auc is not None else None,
      "recall": round(recall, 4) if recall is not None else None,
      "specificity": round(specificity, 4) if specificity is not None else None,
      "false_positive_rate": round(fpr, 4) if fpr is not None else None,
      "precision": round(precision, 4) if precision is not None else None,
      "f1_score": round(f1, 4) if f1 is not None else None,
      "ece_15_bins": cal["ece"],
      "brier_score": cal["brier_score"],
      "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
  }


def plot_reliability_diagram(
    combined_summary: Dict[str, Any],
    adult_summary: Dict[str, Any],
    ped_summary: Dict[str, Any],
    out_png: str,
):
  fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=180)
  fig.patch.set_facecolor("#FFFFFF")

  def extract_xy(bins_list: List[Dict[str, Any]]):
    xs, ys, counts = [], [], []
    for b in bins_list:
      if b["count"] > 0 and b["mean_pred_prob"] is not None:
        xs.append(b["mean_pred_prob"])
        ys.append(b["observed_pos_rate"])
        counts.append(b["count"])
    return np.array(xs), np.array(ys), np.array(counts)

  # Panel A: Combined Test Reliability (Uncalibrated vs Cohort-Calibrated)
  ax = axes[0]
  ax.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.4, label="Perfect Calibration (y = x)")
  x_b, y_b, _ = extract_xy(combined_summary["before_bins"])
  x_a, y_a, _ = extract_xy(combined_summary["after_bins"])
  ax.plot(
      x_b,
      y_b,
      "o-",
      color="#DC2626",
      linewidth=2.0,
      markersize=5,
      label=(
          f"Uncalibrated (T=1.0)\n"
          f"ECE={combined_summary['before_calibration']['ece']:.4f}, "
          f"Brier={combined_summary['before_calibration']['brier_score']:.4f}"
      ),
  )
  ax.plot(
      x_a,
      y_a,
      "s-",
      color="#16A34A",
      linewidth=2.2,
      markersize=5.5,
      label=(
          f"Cohort Temperature-Scaled\n"
          f"ECE={combined_summary['after_calibration']['ece']:.4f}, "
          f"Brier={combined_summary['after_calibration']['brier_score']:.4f}"
      ),
  )
  ax.set_title(
      f"A. Combined Test Reliability Diagram (n={combined_summary['samples_count']})",
      fontsize=11,
      fontweight="bold",
  )
  ax.set_xlabel("Mean Predicted Probability", fontsize=10)
  ax.set_ylabel("Observed Pneumonia Frequency", fontsize=10)
  ax.set_xlim(-0.02, 1.02)
  ax.set_ylim(-0.02, 1.02)
  ax.grid(True, linestyle=":", alpha=0.5)
  ax.legend(loc="upper left", fontsize=8.5, frameon=True)

  # Panel B: Cohort Split Comparison (Adult vs Pediatric After vs Before)
  ax2 = axes[1]
  ax2.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.4, label="Perfect Calibration")
  x_ab, y_ab, _ = extract_xy(adult_summary["before_bins"])
  x_aa, y_aa, _ = extract_xy(adult_summary["after_bins"])
  x_pb, y_pb, _ = extract_xy(ped_summary["before_bins"])
  x_pa, y_pa, _ = extract_xy(ped_summary["after_bins"])

  ax2.plot(
      x_ab,
      y_ab,
      "o--",
      color="#F97316",
      alpha=0.75,
      linewidth=1.5,
      markersize=4,
      label=f"Adult Uncal (ECE={adult_summary['before_calibration']['ece']:.4f})",
  )
  ax2.plot(
      x_aa,
      y_aa,
      "o-",
      color="#2563EB",
      linewidth=2.2,
      markersize=5,
      label=f"Adult Scaled (ECE={adult_summary['after_calibration']['ece']:.4f})",
  )
  ax2.plot(
      x_pb,
      y_pb,
      "^--",
      color="#A855F7",
      alpha=0.75,
      linewidth=1.5,
      markersize=4,
      label=f"Pediatric Uncal (ECE={ped_summary['before_calibration']['ece']:.4f})",
  )
  ax2.plot(
      x_pa,
      y_pa,
      "^-",
      color="#059669",
      linewidth=2.2,
      markersize=5,
      label=f"Pediatric Scaled (ECE={ped_summary['after_calibration']['ece']:.4f})",
  )
  ax2.set_title(
      f"B. Cohort Reliability: Adult (n={adult_summary['samples_count']}) vs. Pediatric (n={ped_summary['samples_count']})",
      fontsize=11,
      fontweight="bold",
  )
  ax2.set_xlabel("Mean Predicted Probability", fontsize=10)
  ax2.set_ylabel("Observed Pneumonia Frequency", fontsize=10)
  ax2.set_xlim(-0.02, 1.02)
  ax2.set_ylim(-0.02, 1.02)
  ax2.grid(True, linestyle=":", alpha=0.5)
  ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

  fig.suptitle(
      "PneumoScan AI v3.0: L-BFGS Temperature Scaling Reliability Audit (15 Equal-Width Bins)",
      fontsize=12.5,
      fontweight="bold",
      y=0.99,
  )
  plt.tight_layout(rect=[0, 0, 1, 0.95])
  os.makedirs(os.path.dirname(out_png), exist_ok=True)
  plt.savefig(out_png, dpi=180)
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description="PneumoScan AI v3.0 Temperature Scaling & Fairness Audit")
  parser.add_argument("--manifest", default="data/unified_splits.csv")
  parser.add_argument("--weights", default="models/v2/densenet_unified.pth")
  parser.add_argument("--thresholds", default="results/v2/unified_thresholds.json")
  parser.add_argument("--out_params", default="models/v3/calibration_params.json")
  parser.add_argument("--out_json", default="results/v3/calibration_and_fairness.json")
  parser.add_argument("--out_png", default="results/v3/reliability_diagram.png")
  parser.add_argument("--device", default="auto")
  args = parser.parse_args()

  if args.device == "auto":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  else:
    device = torch.device(args.device)
  print(f"[V3 Calibration & Fairness Audit] Device: {device}")

  df = pd.read_csv(args.manifest)
  val_df = df[df["split"] == "val"].copy().reset_index(drop=True)
  test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
  print(f"[Manifest] Val split: {len(val_df)} scans | Test split: {len(test_df)} scans")

  with open(args.thresholds, "r", encoding="utf-8") as f:
    v2_th = json.load(f)

  # Load V2 unified model strictly read-only
  model = timm.create_model("densenet121", pretrained=False, num_classes=2)
  model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
  model.to(device)
  model.eval()

  # 1. Extract Validation Logits and fit Temperature Scaling STRICTLY on split == 'val'
  val_logits, val_labels = extract_logits(
      model, val_df, device, desc="Extracting Val Logits (Fitting Only)"
  )
  val_adult_mask = (val_df["cohort"] == "adult").values
  val_ped_mask = (val_df["cohort"] == "pediatric").values

  fit_adult = fit_temperature_lbfgs(val_logits[val_adult_mask], val_labels[val_adult_mask])
  fit_ped = fit_temperature_lbfgs(val_logits[val_ped_mask], val_labels[val_ped_mask])
  fit_overall = fit_temperature_lbfgs(val_logits, val_labels)

  t_adult = fit_adult["temperature"]
  t_ped = fit_ped["temperature"]
  t_overall = fit_overall["temperature"]

  print(f"[L-BFGS Val Fit] T_adult={t_adult:.4f} (NLL {fit_adult['val_nll_before']:.4f}->{fit_adult['val_nll_after']:.4f})")
  print(f"[L-BFGS Val Fit] T_pediatric={t_ped:.4f} (NLL {fit_ped['val_nll_before']:.4f}->{fit_ped['val_nll_after']:.4f})")
  print(f"[L-BFGS Val Fit] T_overall={t_overall:.4f} (NLL {fit_overall['val_nll_before']:.4f}->{fit_overall['val_nll_after']:.4f})")

  # Map V2 thresholds to exact Temperature-Scaled equivalents
  u_t_low = float(v2_th["t_low"])
  u_t_high = float(v2_th["t_high"])
  a_t_low = float(v2_th["cohorts"]["adult"]["t_low"])
  a_t_high = float(v2_th["cohorts"]["adult"]["t_high"])
  p_t_low = float(v2_th["cohorts"]["pediatric"]["t_low"])
  p_t_high = float(v2_th["cohorts"]["pediatric"]["t_high"])

  calibration_params = {
      "timestamp": datetime.now().isoformat(),
      "source_weights": args.weights,
      "source_thresholds": args.thresholds,
      "fitting_split": "val",
      "val_counts": {
          "overall": int(len(val_df)),
          "adult": int(np.sum(val_adult_mask)),
          "pediatric": int(np.sum(val_ped_mask)),
      },
      "temperatures": {
          "overall": t_overall,
          "adult": t_adult,
          "pediatric": t_ped,
      },
      "lbfgs_val_fit": {
          "overall": fit_overall,
          "adult": fit_adult,
          "pediatric": fit_ped,
      },
      "calibrated_thresholds": {
          "overall": {
              "uncalibrated_t_low": u_t_low,
              "uncalibrated_t_high": u_t_high,
              "calibrated_t_low": round(map_threshold_for_temperature(u_t_low, t_overall), 6),
              "calibrated_t_high": round(map_threshold_for_temperature(u_t_high, t_overall), 6),
          },
          "adult": {
              "uncalibrated_t_low": a_t_low,
              "uncalibrated_t_high": a_t_high,
              "calibrated_t_low": round(map_threshold_for_temperature(a_t_low, t_adult), 6),
              "calibrated_t_high": round(map_threshold_for_temperature(a_t_high, t_adult), 6),
          },
          "pediatric": {
              "uncalibrated_t_low": p_t_low,
              "uncalibrated_t_high": p_t_high,
              "calibrated_t_low": round(map_threshold_for_temperature(p_t_low, t_ped), 6),
              "calibrated_t_high": round(map_threshold_for_temperature(p_t_high, t_ped), 6),
          },
      },
  }
  os.makedirs(os.path.dirname(args.out_params), exist_ok=True)
  with open(args.out_params, "w", encoding="utf-8") as f:
    json.dump(calibration_params, f, indent=2)
  print(f"[Saved] Calibration parameters written to {args.out_params}")

  # 2. Extract Test Logits strictly ONCE on split == 'test' (n = 4,773)
  test_logits, test_labels = extract_logits(
      model, test_df, device, desc="One-Pass Test Logits (n=4773)"
  )
  p_test_uncal = logits_to_positive_probs(test_logits, temperature=1.0)
  p_test_overall_t = logits_to_positive_probs(test_logits, temperature=t_overall)

  test_adult_mask = (test_df["cohort"] == "adult").values
  test_ped_mask = (test_df["cohort"] == "pediatric").values

  p_test_adult_cal = logits_to_positive_probs(test_logits[test_adult_mask], temperature=t_adult)
  p_test_ped_cal = logits_to_positive_probs(test_logits[test_ped_mask], temperature=t_ped)

  # Cohort-routed calibrated probabilities on Combined Test
  p_test_cohort_cal = np.empty_like(p_test_uncal)
  p_test_cohort_cal[test_adult_mask] = p_test_adult_cal
  p_test_cohort_cal[test_ped_mask] = p_test_ped_cal

  ped_cal_summary = summarize_before_after(
      test_labels[test_ped_mask], p_test_uncal[test_ped_mask], p_test_ped_cal, "Pediatric Test (Kermany)"
  )
  adult_cal_summary = summarize_before_after(
      test_labels[test_adult_mask], p_test_uncal[test_adult_mask], p_test_adult_cal, "Adult Test (RSNA >=18y)"
  )
  combined_cohort_cal_summary = summarize_before_after(
      test_labels, p_test_uncal, p_test_cohort_cal, "Combined Test (Cohort-Specific T)"
  )
  combined_overall_cal_summary = summarize_before_after(
      test_labels, p_test_uncal, p_test_overall_t, "Combined Test (Single T_overall)"
  )

  # Generate 2-panel Reliability Diagram
  plot_reliability_diagram(
      combined_cohort_cal_summary,
      adult_cal_summary,
      ped_cal_summary,
      args.out_png,
  )
  print(f"[Saved] Reliability diagram written to {args.out_png}")

  # 3. Comprehensive Clinical Subgroup Fairness & Error Breakdown on Adult RSNA Test
  adult_df = test_df[test_adult_mask].copy().reset_index(drop=True)
  adult_y = test_labels[test_adult_mask]
  adult_p_cal = p_test_adult_cal
  adult_cutoff_cal = calibration_params["calibrated_thresholds"]["adult"]["calibrated_t_high"]

  # 3a. RSNA Detailed Class Breakdown
  detailed_classes: Dict[str, Any] = {}
  for cls_name in ["Normal", "No Lung Opacity / Not Normal", "Lung Opacity"]:
    mask = (adult_df["detailed_class"] == cls_name).values
    if int(np.sum(mask)) == 0:
      continue
    y_sub = adult_y[mask]
    p_sub = adult_p_cal[mask]
    y_pred = (p_sub >= adult_cutoff_cal).astype(int)
    n_sub = int(np.sum(mask))
    flagged = int(np.sum(y_pred == 1))
    if cls_name == "Lung Opacity":
      detailed_classes[cls_name] = {
          "n": n_sub,
          "true_positives": flagged,
          "false_negatives": n_sub - flagged,
          "recall": round(flagged / n_sub, 4),
          "mean_calibrated_prob": round(float(np.mean(p_sub)), 4),
      }
    else:
      detailed_classes[cls_name] = {
          "n": n_sub,
          "true_negatives": n_sub - flagged,
          "false_positives": flagged,
          "specificity": round((n_sub - flagged) / n_sub, 4),
          "false_positive_rate": round(flagged / n_sub, 4),
          "mean_calibrated_prob": round(float(np.mean(p_sub)), 4),
      }

  # 3b. Projection View Parity (PA vs AP)
  view_parity: Dict[str, Any] = {}
  for view in ["PA", "AP"]:
    mask = (adult_df["view_position"] == view).values
    view_parity[view] = compute_subgroup_metrics(adult_y[mask], adult_p_cal[mask], adult_cutoff_cal)

  # 3c. Sex Parity (M vs F)
  sex_parity: Dict[str, Any] = {}
  for sx in ["M", "F"]:
    mask = (adult_df["sex"] == sx).values
    sex_parity[sx] = compute_subgroup_metrics(adult_y[mask], adult_p_cal[mask], adult_cutoff_cal)

  # 3d. Adult Age Bracket Parity (18-39, 40-59, 60+)
  ages = pd.to_numeric(adult_df["age_years"], errors="coerce").values
  age_brackets_def = [
      ("18-39", (ages >= 18) & (ages <= 39)),
      ("40-59", (ages >= 40) & (ages <= 59)),
      ("60+", (ages >= 60)),
  ]
  age_bracket_parity: Dict[str, Any] = {}
  for b_name, mask in age_brackets_def:
    age_bracket_parity[b_name] = compute_subgroup_metrics(adult_y[mask], adult_p_cal[mask], adult_cutoff_cal)

  # Strip full bin arrays from JSON top-level summaries to keep JSON readable while preserving full calibration tables
  def compact_cal(summary: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in summary.items() if k not in ("before_bins", "after_bins")}

  report = {
      "timestamp": datetime.now().isoformat(),
      "model_weights": args.weights,
      "calibration_params_file": args.out_params,
      "reliability_diagram_file": args.out_png,
      "temperatures_fitted_on_val": calibration_params["temperatures"],
      "calibrated_thresholds": calibration_params["calibrated_thresholds"],
      "calibration_evaluation_test": {
          "pediatric_test": compact_cal(ped_cal_summary),
          "adult_test": compact_cal(adult_cal_summary),
          "combined_test_cohort_temp": compact_cal(combined_cohort_cal_summary),
          "combined_test_overall_temp": compact_cal(combined_overall_cal_summary),
      },
      "subgroup_fairness_adult_test": {
          "operating_threshold_calibrated_t_high": adult_cutoff_cal,
          "operating_threshold_uncalibrated_equivalent": a_t_high,
          "rsna_detailed_class_breakdown": detailed_classes,
          "projection_view_parity": view_parity,
          "sex_parity": sex_parity,
          "age_bracket_parity": age_bracket_parity,
      },
  }

  os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
  with open(args.out_json, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
  print(f"[Saved] Full calibration & fairness report written to {args.out_json}")
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
