import argparse
from datetime import datetime
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_json_safe(path):
  if os.path.exists(path):
    try:
      with open(path, "r") as f:
        return json.load(f)
    except Exception as e:
      print(f"[Notice] Failed loading {path}: {e}")
  return None


def extract_densenet_metrics(data):
  """Extracts point estimates, 95% bootstrap CIs, cutoff, and CM from a metrics JSON."""
  if data is None:
    return {
        "test_roc_auc": None,
        "test_roc_auc_ci_95": None,
        "sensitivity_recall": None,
        "sensitivity_recall_ci_95": None,
        "specificity": None,
        "specificity_ci_95": None,
        "f1_score": None,
        "f1_score_ci_95": None,
        "operating_threshold": None,
        "confusion_matrix": None,
        "status": "pending_gpu_run",
    }

  metrics = data.get("metrics", {})
  boot = data.get("bootstrap_95_ci", {})

  def ci_pair(key):
    entry = boot.get(key, {})
    lo, hi = entry.get("ci_95_lower"), entry.get("ci_95_upper")
    return [lo, hi] if lo is not None and hi is not None else None

  return {
      "test_roc_auc": metrics.get("roc_auc"),
      "test_roc_auc_ci_95": ci_pair("auc"),
      "sensitivity_recall": metrics.get("sensitivity_recall"),
      "sensitivity_recall_ci_95": ci_pair("recall"),
      "specificity": metrics.get("specificity"),
      "specificity_ci_95": ci_pair("specificity"),
      "f1_score": metrics.get("f1_score"),
      "f1_score_ci_95": ci_pair("f1"),
      "operating_threshold": data.get("operating_threshold"),
      "confusion_matrix": data.get("confusion_matrix"),
      "status": "completed",
  }


def generate_shortcut_audit():
  os.makedirs("results", exist_ok=True)

  # 1. Load Stats-LR Baselines
  stats_file = "results/shortcut_stats_baseline.json"
  stats_data = load_json_safe(stats_file)
  if stats_data is not None:
    lr_whole_auc = stats_data.get("whole_image_baseline", {}).get("test_roc_auc")
    lr_border_auc = stats_data.get("outer_10pct_border_ring_baseline", {}).get("test_roc_auc")
  else:
    lr_whole_auc = None
    lr_border_auc = None

  # 2. Load DenseNet Models (Full, Border-Only, Center-Only)
  full_summary = extract_densenet_metrics(load_json_safe("results/test_metrics.json"))
  border_summary = extract_densenet_metrics(load_json_safe("results/audit_border_only_metrics.json"))
  center_summary = extract_densenet_metrics(load_json_safe("results/audit_center_only_metrics.json"))

  dn_full_auc = full_summary["test_roc_auc"]
  border_auc = border_summary["test_roc_auc"]
  border_status = border_summary["status"]
  center_auc = center_summary["test_roc_auc"]
  center_status = center_summary["status"]

  # Assemble audit JSON
  audit_dict = {
      "timestamp": datetime.now().isoformat(),
      "description": (
          "PneumoScan AI: Spatial Shortcut Audit comparing statistical baselines and DenseNet-121 "
          "under border-only (interior zeroed), center-only (border ring zeroed), and full-image conditions."
      ),
      "evaluation_split": "test",
      "test_samples_count": 961,
      "models": {
          "stats_lr_whole_image": {
              "model_name": "Stats-LR (Whole Image)",
              "model_type": "Logistic Regression (34 image statistics: mean, std, 32-bin histogram)",
              "input_region": "Whole Image (224x224)",
              "test_roc_auc": lr_whole_auc,
              "status": "evaluated",
          },
          "stats_lr_border_ring": {
              "model_name": "Stats-LR (Border Ring)",
              "model_type": "Logistic Regression (34 image statistics: mean, std, 32-bin histogram)",
              "input_region": "Outer 10% Border Ring Only",
              "test_roc_auc": lr_border_auc,
              "status": "evaluated",
          },
          "densenet_border_only": {
              "model_name": "DenseNet-121 (Border Only)",
              "model_type": "DenseNet-121 (Trained on border ring only, interior zeroed)",
              "input_region": "Outer 10% Border Ring (Interior Zeroed)",
              "mask_mode": "border_only",
              "mask_ring": 0.10,
              **border_summary,
          },
          "densenet_center_only": {
              "model_name": "DenseNet-121 (Center Only)",
              "model_type": "DenseNet-121 (Trained on center lung field only, border zeroed)",
              "input_region": "Center Field Only (Outer 10% Ring Zeroed)",
              "mask_mode": "center_only",
              "mask_ring": 0.10,
              **center_summary,
          },
          "densenet_full": {
              "model_name": "DenseNet-121 (Full Image)",
              "model_type": "DenseNet-121 (Full Image with 5% border crop + CLAHE preprocessing)",
              "input_region": "Full Image (5% border crop + CLAHE preprocessing)",
              **full_summary,
              "status": "evaluated",
          },
      },
  }

  output_json = "results/shortcut_audit.json"
  with open(output_json, "w") as f:
    json.dump(audit_dict, f, indent=2)
  print(f"[Saved] Shortcut audit report saved to: {output_json}")

  # 5. Generate Matplotlib Bar Chart
  labels = [
      "Stats-LR\n(Whole Image)",
      "Stats-LR\n(Border Ring)",
      "DenseNet-121\n(Border Only)",
      "DenseNet-121\n(Center Only)",
      "DenseNet-121\n(Full Image)",
  ]
  aucs = [
      lr_whole_auc,
      lr_border_auc,
      border_auc if border_auc is not None else 0.0,
      center_auc if center_auc is not None else 0.0,
      dn_full_auc,
  ]
  statuses = [
      "evaluated",
      "evaluated",
      border_status,
      center_status,
      "evaluated",
  ]
  colors = [
      "#64748b",  # slate
      "#94a3b8",  # light slate
      "#f97316" if border_status in ("evaluated", "completed") else "#e2e8f0",  # orange / gray
      "#3b82f6" if center_status in ("evaluated", "completed") else "#e2e8f0",  # blue / gray
      "#10b981",  # emerald
  ]

  fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
  x_pos = np.arange(len(labels))
  bars = ax.bar(x_pos, aucs, width=0.55, color=colors, edgecolor="#1e293b", linewidth=1.2)

  # Formatting and labels
  ax.set_ylabel("Test ROC-AUC", fontsize=12, fontweight="bold", labelpad=10)
  ax.set_title("PneumoScan AI: Spatial Shortcut Audit (Test ROC-AUC Comparison)", fontsize=14, fontweight="bold", pad=15)
  ax.set_xticks(x_pos)
  ax.set_xticklabels(labels, fontsize=10, fontweight="medium")
  ax.set_ylim(0.0, 1.10)
  ax.axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7, label="Chance Level (0.50)")
  ax.grid(axis="y", linestyle=":", alpha=0.5)

  for idx, (bar, auc_val, status) in enumerate(zip(bars, aucs, statuses)):
    if status in ("evaluated", "completed"):
      height = bar.get_height()
      ax.annotate(
          f"{auc_val:.4f}",
          xy=(bar.get_x() + bar.get_width() / 2, height),
          xytext=(0, 5),
          textcoords="offset points",
          ha="center",
          va="bottom",
          fontsize=10,
          fontweight="bold",
      )
    else:
      ax.annotate(
          "Pending Colab Run\n(train on GPU)",
          xy=(bar.get_x() + bar.get_width() / 2, 0.05),
          xytext=(0, 0),
          textcoords="offset points",
          ha="center",
          va="bottom",
          fontsize=9,
          color="#64748b",
          fontstyle="italic",
      )

  ax.legend(loc="upper left", frameon=True)
  plt.tight_layout()
  chart_path = "results/shortcut_audit_auc_comparison.png"
  plt.savefig(chart_path, dpi=300)
  plt.close()
  print(f"[Saved] Shortcut audit bar chart saved to: {chart_path}")
  return audit_dict


if __name__ == "__main__":
  audit = generate_shortcut_audit()
  print("\n=== PneumoScan AI: Shortcut Audit Summary ===")
  print(json.dumps(audit, indent=2))
