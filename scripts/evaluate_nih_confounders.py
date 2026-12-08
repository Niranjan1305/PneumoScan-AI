import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import timm
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CONFOUNDER_PATHOLOGIES = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Fibrosis",
]


def parse_nih_age_years(age_raw: Any) -> float:
  if pd.isna(age_raw):
    return float("nan")
  s = str(age_raw).strip().upper()
  m = re.match(r"^(\d+(?:\.\d+)?)\s*([YMWD]?)$", s)
  if not m:
    return float("nan")
  val = float(m.group(1))
  unit = m.group(2) or "Y"
  if unit == "Y":
    return val
  if unit == "M":
    return val / 12.0
  if unit == "W":
    return val / 52.0
  if unit == "D":
    return val / 365.25
  return float("nan")


class NIHEvalDataset(Dataset):
  """Preprocesses NIH PNGs identically to V2/V3 unified model (5% crop + CLAHE + 224x224)."""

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
    fp = self.df.iloc[idx]["filepath"]
    img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
    if img is None:
      raise FileNotFoundError(f"Unable to read NIH image: {fp}")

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
    return tensor, idx


def logits_to_pos_probs(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
  scaled = logits.astype(np.float64) / float(temp)
  scaled -= np.max(scaled, axis=1, keepdims=True)
  exps = np.exp(scaled)
  return (exps / np.sum(exps, axis=1, keepdims=True))[:, 1]


def summarize_triage_slice(
    p_cal: np.ndarray,
    p_uncal: np.ndarray,
    mask: np.ndarray,
    t_low: float,
    t_high: float,
    label_name: str,
) -> Dict[str, Any]:
  n = int(np.sum(mask))
  if n == 0:
    return {"label": label_name, "n": 0}
  sub_cal = p_cal[mask]
  sub_uncal = p_uncal[mask]

  norm_cnt = int(np.sum(sub_cal < t_low))
  uncert_cnt = int(np.sum((sub_cal >= t_low) & (sub_cal < t_high)))
  pos_cnt = int(np.sum(sub_cal >= t_high))

  return {
      "label": label_name,
      "n": n,
      "normal_triage_count": norm_cnt,
      "normal_triage_pct": round(100.0 * norm_cnt / n, 2),
      "uncertain_triage_count": uncert_cnt,
      "uncertain_triage_pct": round(100.0 * uncert_cnt / n, 2),
      "positive_triage_count": pos_cnt,
      "positive_triage_pct": round(100.0 * pos_cnt / n, 2),
      "flagged_or_uncertain_pct": round(100.0 * (uncert_cnt + pos_cnt) / n, 2),
      "mean_calibrated_prob": round(float(np.mean(sub_cal)), 4),
      "mean_uncalibrated_prob": round(float(np.mean(sub_uncal)), 4),
  }


def plot_confounder_bars(
    normal_entry: Dict[str, Any],
    confounder_entries: List[Dict[str, Any]],
    pneumonia_entry: Dict[str, Any],
    t_low_cal: float,
    t_high_cal: float,
    t_adult: float,
    out_png: str,
):
  # Order: Pneumonia at top, then confounders sorted by positive_triage_pct DESC, then No Finding at bottom
  sorted_conf = sorted(confounder_entries, key=lambda x: x["positive_triage_pct"], reverse=True)
  rows = [pneumonia_entry] + sorted_conf + [normal_entry]
  rows = [r for r in rows if r.get("n", 0) > 0]

  # Reverse for matplotlib barh (bottom-to-top -> top row is rows[0])
  rows_plot = list(reversed(rows))
  y_pos = np.arange(len(rows_plot))

  norm_vals = np.array([r["normal_triage_pct"] for r in rows_plot], dtype=np.float64)
  uncert_vals = np.array([r["uncertain_triage_pct"] for r in rows_plot], dtype=np.float64)
  pos_vals = np.array([r["positive_triage_pct"] for r in rows_plot], dtype=np.float64)

  labels = [
      (
          f"{r['label']} (True Pos)"
          if r["label"] == "Pneumonia"
          else (f"{r['label']} (Clean Control)" if r["label"] == "No Finding" else r["label"])
      )
      + f"  [n={r['n']}]"
      for r in rows_plot
  ]

  fig, ax = plt.subplots(figsize=(12.5, 6.8), dpi=180)
  fig.patch.set_facecolor("#FFFFFF")

  ax.barh(y_pos, norm_vals, color="#16A34A", alpha=0.88, height=0.68, label=f"Normal Rule-Out (p < {t_low_cal:.4f})")
  ax.barh(
      y_pos,
      uncert_vals,
      left=norm_vals,
      color="#F59E0B",
      alpha=0.90,
      height=0.68,
      label=f"Uncertain / Gray-Zone ({t_low_cal:.4f} <= p < {t_high_cal:.4f})",
  )
  ax.barh(
      y_pos,
      pos_vals,
      left=norm_vals + uncert_vals,
      color="#DC2626",
      alpha=0.88,
      height=0.68,
      label=f"Positive Triage (p >= {t_high_cal:.4f})",
  )

  for idx, (nv, uv, pv) in enumerate(zip(norm_vals, uncert_vals, pos_vals)):
    if nv >= 9.0:
      ax.text(nv / 2.0, idx, f"{nv:.1f}%", va="center", ha="center", color="#FFFFFF", fontsize=8, fontweight="bold")
    if uv >= 9.0:
      ax.text(nv + uv / 2.0, idx, f"{uv:.1f}%", va="center", ha="center", color="#111827", fontsize=8, fontweight="bold")
    if pv >= 9.0:
      ax.text(nv + uv + pv / 2.0, idx, f"{pv:.1f}%", va="center", ha="center", color="#FFFFFF", fontsize=8, fontweight="bold")

  ax.set_yticks(y_pos)
  ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
  ax.set_xlim(0, 100)
  ax.set_xlabel("Percentage of Adult NIH Scans (%) — Calibrated with T_adult", fontsize=10, fontweight="bold")
  ax.set_title(
      f"PneumoScan AI v3.0: Zero-Shot NIH ChestX-ray14 External Confounder Stress Test (T_adult={t_adult:.4f})\n"
      "Distribution across Rule-Out Normal, Gray-Zone Referral, and Elevated Positive Triage",
      fontsize=11.5,
      fontweight="bold",
      pad=12,
  )
  ax.grid(axis="x", linestyle=":", alpha=0.45)
  ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=True, fontsize=9)
  plt.tight_layout()
  os.makedirs(os.path.dirname(out_png), exist_ok=True)
  plt.savefig(out_png, dpi=180, bbox_inches="tight")
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description="PneumoScan AI v3.0 External NIH Confounder Stress Test")
  parser.add_argument("--nih_csv", default="data/nih_sample/sample_labels.csv")
  parser.add_argument("--nih_img_dir", default="data/nih_sample/images")
  parser.add_argument("--weights", default="models/v2/densenet_unified.pth")
  parser.add_argument("--cal_params", default="models/v3/calibration_params.json")
  parser.add_argument("--thresholds", default="results/v2/unified_thresholds.json")
  parser.add_argument("--out_json", default="results/v3/nih_confounder_audit.json")
  parser.add_argument("--out_png", default="results/v3/nih_confounder_rates.png")
  parser.add_argument("--device", default="auto")
  args = parser.parse_args()

  device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else "cpu" if args.device == "auto" else args.device)
  print(f"[NIH External Stress Test] Device: {device}")

  with open(args.cal_params, "r", encoding="utf-8") as f:
    cal_params = json.load(f)
  with open(args.thresholds, "r", encoding="utf-8") as f:
    v2_th = json.load(f)

  t_adult = float(cal_params["temperatures"]["adult"])
  uncal_t_low = float(v2_th["cohorts"]["adult"]["t_low"])
  uncal_t_high = float(v2_th["cohorts"]["adult"]["t_high"])
  cal_t_low = float(cal_params["calibrated_thresholds"]["adult"]["calibrated_t_low"])
  cal_t_high = float(cal_params["calibrated_thresholds"]["adult"]["calibrated_t_high"])

  raw_df = pd.read_csv(args.nih_csv)
  raw_df["age_years"] = raw_df["Patient Age"].apply(parse_nih_age_years)
  raw_df["filepath"] = raw_df["Image Index"].apply(lambda fn: os.path.join(args.nih_img_dir, fn))
  raw_df["label_set"] = raw_df["Finding Labels"].apply(
      lambda s: set(x.strip() for x in str(s).split("|") if x.strip())
  )

  adult_df = raw_df[raw_df["age_years"] >= 18.0].copy().reset_index(drop=True)
  ped_excluded = int((raw_df["age_years"] < 18.0).sum())
  print(
      f"[NIH Dataset] Total={len(raw_df)} | Adult (>=18y) kept={len(adult_df)} | "
      f"Pediatric (<18y) excluded={ped_excluded}"
  )

  model = timm.create_model("densenet121", pretrained=False, num_classes=2)
  model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
  model.to(device)
  model.eval()

  loader = DataLoader(
      NIHEvalDataset(adult_df),
      batch_size=64,
      shuffle=False,
      num_workers=4,
      pin_memory=(device.type == "cuda"),
  )

  logits_parts: List[np.ndarray] = []
  with torch.no_grad():
    for x, _ in tqdm(loader, desc="Scoring NIH Adult Cohort", ncols=95):
      x = x.to(device, non_blocking=True)
      logits_parts.append(model(x).cpu().numpy())

  logits = np.concatenate(logits_parts, axis=0)
  p_uncal = logits_to_pos_probs(logits, temp=1.0)
  p_cal = logits_to_pos_probs(logits, temp=t_adult)

  label_sets = adult_df["label_set"].tolist()
  has_pneumonia = np.array(["Pneumonia" in s for s in label_sets], dtype=bool)
  no_finding_mask = np.array([s == {"No Finding"} for s in label_sets], dtype=bool)

  # Primary audit using Temperature-Scaled equivalent cutoffs [cal_t_low, cal_t_high]
  normal_cal = summarize_triage_slice(p_cal, p_uncal, no_finding_mask, cal_t_low, cal_t_high, "No Finding")
  pneumonia_cal = summarize_triage_slice(p_cal, p_uncal, has_pneumonia, cal_t_low, cal_t_high, "Pneumonia")

  confounders_cal: List[Dict[str, Any]] = []
  for path_name in CONFOUNDER_PATHOLOGIES:
    c_mask = np.array([(path_name in s) and ("Pneumonia" not in s) for s in label_sets], dtype=bool)
    entry = summarize_triage_slice(p_cal, p_uncal, c_mask, cal_t_low, cal_t_high, path_name)
    entry["false_positive_rate_at_t_high_pct"] = entry.get("positive_triage_pct", 0.0)
    confounders_cal.append(entry)

  # Also evaluate direct uncalibrated [t_low, t_high] on calibrated probabilities as secondary reference
  normal_direct = summarize_triage_slice(p_cal, p_uncal, no_finding_mask, uncal_t_low, uncal_t_high, "No Finding")
  pneumonia_direct = summarize_triage_slice(p_cal, p_uncal, has_pneumonia, uncal_t_low, uncal_t_high, "Pneumonia")
  confounders_direct: List[Dict[str, Any]] = []
  for path_name in CONFOUNDER_PATHOLOGIES:
    c_mask = np.array([(path_name in s) and ("Pneumonia" not in s) for s in label_sets], dtype=bool)
    confounders_direct.append(
        summarize_triage_slice(p_cal, p_uncal, c_mask, uncal_t_low, uncal_t_high, path_name)
    )

  # External NIH ROC-AUC metrics
  auc_pneumonia_vs_all = float(roc_auc_score(has_pneumonia.astype(int), p_cal))
  pneu_or_clean = has_pneumonia | no_finding_mask
  auc_pneumonia_vs_clean_normal = float(
      roc_auc_score(has_pneumonia[pneu_or_clean].astype(int), p_cal[pneu_or_clean])
  )

  # Generate stacked bar chart
  plot_confounder_bars(
      normal_cal,
      confounders_cal,
      pneumonia_cal,
      cal_t_low,
      cal_t_high,
      t_adult,
      args.out_png,
  )
  print(f"[Saved] Confounder bar chart saved to {args.out_png}")

  n_clean = max(normal_cal["n"], 1)
  clean_spec_t_low = round(normal_cal["normal_triage_count"] / n_clean, 4)
  clean_spec_t_high = round((n_clean - normal_cal["positive_triage_count"]) / n_clean, 4)

  report = {
      "timestamp": datetime.now().isoformat(),
      "dataset_source": "Kaggle nih-chest-xrays/sample (sample_labels.csv)",
      "model_weights": args.weights,
      "temperature_adult": t_adult,
      "adult_thresholds": {
          "uncalibrated_v2": {"t_low": uncal_t_low, "t_high": uncal_t_high},
          "calibrated_v3_equivalent": {"t_low": cal_t_low, "t_high": cal_t_high},
      },
      "cohort_counts": {
          "nih_total_images": int(len(raw_df)),
          "adult_kept_ge_18y": int(len(adult_df)),
          "pediatric_excluded_lt_18y": ped_excluded,
          "no_finding_adult_count": int(np.sum(no_finding_mask)),
          "pneumonia_labeled_adult_count": int(np.sum(has_pneumonia)),
          "non_pneumonia_abnormal_adult_count": int(np.sum((~has_pneumonia) & (~no_finding_mask))),
      },
      "external_roc_auc": {
          "pneumonia_vs_all_other_adult": round(auc_pneumonia_vs_all, 4),
          "pneumonia_vs_clean_no_finding": round(auc_pneumonia_vs_clean_normal, 4),
      },
      "clean_normal_specificity_no_finding": {
          "n": normal_cal["n"],
          "specificity_below_t_low": clean_spec_t_low,
          "specificity_below_t_high": clean_spec_t_high,
          "uncertain_gray_zone_pct": normal_cal["uncertain_triage_pct"],
          "false_positive_at_t_high_pct": normal_cal["positive_triage_pct"],
          "calibrated_operating_point_breakdown": normal_cal,
          "direct_uncal_cutoff_on_cal_prob_breakdown": normal_direct,
      },
      "pneumonia_detection_nih_adult": {
          "calibrated_operating_point": pneumonia_cal,
          "recall_at_t_high_pct": pneumonia_cal.get("positive_triage_pct"),
          "flagged_positive_or_uncertain_pct": pneumonia_cal.get("flagged_or_uncertain_pct"),
          "direct_uncal_cutoff_on_cal_prob": pneumonia_direct,
      },
      "confounder_pathology_breakdown_excluding_pneumonia": {
          "operating_point": "calibrated_v3_equivalent [0.085077, 0.376151] matching V2 [0.2226, 0.4338]",
          "pathologies": sorted(confounders_cal, key=lambda x: x.get("positive_triage_pct", 0.0), reverse=True),
          "direct_uncal_cutoff_on_cal_prob": sorted(
              confounders_direct, key=lambda x: x.get("positive_triage_pct", 0.0), reverse=True
          ),
      },
      "chart_path": args.out_png,
  }

  os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
  with open(args.out_json, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
  print(f"[Saved] NIH confounder audit written to {args.out_json}")
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
