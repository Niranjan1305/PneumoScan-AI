import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def load_densenet_metrics():
  with open("results/test_metrics.json", "r") as f:
    d = json.load(f)

  ci = d.get("bootstrap_95_ci", {})
  auc_pt = d["metrics"]["roc_auc"]
  auc_lo = ci.get("auc", {}).get("ci_95_lower", auc_pt)
  auc_hi = ci.get("auc", {}).get("ci_95_upper", auc_pt)

  rec_pt = d["metrics"]["sensitivity_recall"]
  rec_lo = ci.get("recall", {}).get("ci_95_lower", rec_pt)
  rec_hi = ci.get("recall", {}).get("ci_95_upper", rec_hi_pt := rec_pt)

  spec_pt = d["metrics"]["specificity"]
  spec_lo = ci.get("specificity", {}).get("ci_95_lower", spec_pt)
  spec_hi = ci.get("specificity", {}).get("ci_95_upper", spec_pt)

  f1_pt = d["metrics"]["f1_score"]
  f1_lo = ci.get("f1", {}).get("ci_95_lower", f1_pt)
  f1_hi = ci.get("f1", {}).get("ci_95_upper", f1_pt)

  cutoff = d.get("operating_threshold", 0.5672)
  params = d.get("parameters_count", 6955906)
  cpu_lat = d.get("cpu_latency_ms_per_image", 172.47)

  latency_file = "results/comparison/densenet121_latency.json"
  if os.path.exists(latency_file):
    with open(latency_file, "r") as lf:
      lat_data = json.load(lf)
      params = lat_data.get("parameters_count", params)
      cpu_lat = lat_data.get("cpu_latency_ms_per_image", cpu_lat)

  return {
      "Model": "DenseNet-121",
      "Parameters": params,
      "CPU_Latency_ms": cpu_lat,
      "Operating_Cutoff": cutoff,
      "Test_AUC": auc_pt,
      "AUC_95_CI": f"[{auc_lo:.4f}, {auc_hi:.4f}]",
      "AUC_Lower": auc_lo,
      "AUC_Upper": auc_hi,
      "Test_Recall": rec_pt,
      "Recall_95_CI": f"[{rec_lo:.4f}, {rec_hi:.4f}]",
      "Recall_Lower": rec_lo,
      "Recall_Upper": rec_hi,
      "Test_Specificity": spec_pt,
      "Specificity_95_CI": f"[{spec_lo:.4f}, {spec_hi:.4f}]",
      "Specificity_Lower": spec_lo,
      "Specificity_Upper": spec_hi,
      "Test_F1": f1_pt,
      "F1_95_CI": f"[{f1_lo:.4f}, {f1_hi:.4f}]",
  }


def load_model_metrics(model_name, display_name):
  metrics_path = f"results/comparison/{model_name}_metrics.json"
  test_path = f"results/comparison/{model_name}_test.json"

  data_path = metrics_path if os.path.exists(metrics_path) else test_path
  if not os.path.exists(data_path):
    print(f"[Warning] Metrics file not found for {model_name} at {data_path}")
    return None

  with open(data_path, "r") as f:
    d = json.load(f)

  ci = d.get("bootstrap_95_ci", {})
  auc_pt = d["metrics"]["roc_auc"]
  auc_lo = ci.get("auc", {}).get("ci_95_lower", auc_pt)
  auc_hi = ci.get("auc", {}).get("ci_95_upper", auc_pt)

  rec_pt = d["metrics"]["sensitivity_recall"]
  rec_lo = ci.get("recall", {}).get("ci_95_lower", rec_pt)
  rec_hi = ci.get("recall", {}).get("ci_95_upper", rec_pt)

  spec_pt = d["metrics"]["specificity"]
  spec_lo = ci.get("specificity", {}).get("ci_95_lower", spec_pt)
  spec_hi = ci.get("specificity", {}).get("ci_95_upper", spec_pt)

  f1_pt = d["metrics"]["f1_score"]
  f1_lo = ci.get("f1", {}).get("ci_95_lower", f1_pt)
  f1_hi = ci.get("f1", {}).get("ci_95_upper", f1_pt)

  cutoff = d.get("operating_threshold", 0.5)
  params = d.get("parameters_count", 0)
  cpu_lat = d.get("cpu_latency_ms_per_image", 0.0)

  return {
      "Model": display_name,
      "Parameters": params,
      "CPU_Latency_ms": cpu_lat,
      "Operating_Cutoff": cutoff,
      "Test_AUC": auc_pt,
      "AUC_95_CI": f"[{auc_lo:.4f}, {auc_hi:.4f}]",
      "AUC_Lower": auc_lo,
      "AUC_Upper": auc_hi,
      "Test_Recall": rec_pt,
      "Recall_95_CI": f"[{rec_lo:.4f}, {rec_hi:.4f}]",
      "Recall_Lower": rec_lo,
      "Recall_Upper": rec_hi,
      "Test_Specificity": spec_pt,
      "Specificity_95_CI": f"[{spec_lo:.4f}, {spec_hi:.4f}]",
      "Specificity_Lower": spec_lo,
      "Specificity_Upper": spec_hi,
      "Test_F1": f1_pt,
      "F1_95_CI": f"[{f1_lo:.4f}, {f1_hi:.4f}]",
  }


def main():
  rows = [load_densenet_metrics()]

  models = [
      ("custom_cnn", "Custom Small CNN"),
      ("efficientnet_b0", "EfficientNet-B0"),
      ("resnet50", "ResNet-50"),
  ]

  for m_id, m_name in models:
    res = load_model_metrics(m_id, m_name)
    if res is not None:
      rows.append(res)

  df = pd.DataFrame(rows)
  os.makedirs("results", exist_ok=True)
  csv_path = "results/comparison.csv"

  # Save CSV with clean columns
  export_cols = [
      "Model",
      "Parameters",
      "CPU_Latency_ms",
      "Operating_Cutoff",
      "Test_AUC",
      "AUC_95_CI",
      "Test_Recall",
      "Recall_95_CI",
      "Test_Specificity",
      "Specificity_95_CI",
      "Test_F1",
      "F1_95_CI",
  ]
  df[export_cols].to_csv(csv_path, index=False)
  print(f"[Comparison] Saved comparison table to: {csv_path}")
  print("\n" + "=" * 100)
  print(df[export_cols].to_string(index=False))
  print("=" * 100)

  # Plotting
  fig, axes = plt.subplots(2, 2, figsize=(14, 10))
  fig.suptitle("PneumoScan AI: Architectural Model Comparison (Test Split)", fontsize=15, fontweight="bold", y=0.98)

  # Palette
  colors = ["#1976D2", "#388E3C", "#F57C00", "#7B1FA2"][:len(df)]

  # 1. Test AUC with 95% CI
  ax = axes[0, 0]
  y_err = [
      df["Test_AUC"] - df["AUC_Lower"],
      df["AUC_Upper"] - df["Test_AUC"],
  ]
  bars = ax.bar(df["Model"], df["Test_AUC"], yerr=y_err, capsize=5, color=colors, alpha=0.85, edgecolor="black")
  ax.set_ylim(0.85, 1.005)
  ax.set_ylabel("ROC AUC (95% CI)")
  ax.set_title("Test ROC AUC by Model Architecture", fontweight="bold")
  ax.grid(axis="y", linestyle="--", alpha=0.5)
  for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval - 0.03, f"{yval:.4f}", ha="center", va="top", color="white", fontweight="bold")

  # 2. Recall vs Specificity at Operating Cutoff
  ax = axes[0, 1]
  x = np.arange(len(df))
  width = 0.35
  rects1 = ax.bar(x - width/2, df["Test_Recall"], width, label="Sensitivity (Recall)", color="#2E7D32", alpha=0.85, edgecolor="black")
  rects2 = ax.bar(x + width/2, df["Test_Specificity"], width, label="Specificity", color="#1565C0", alpha=0.85, edgecolor="black")
  ax.set_xticks(x)
  ax.set_xticklabels(df["Model"])
  ax.set_ylim(0.80, 1.02)
  ax.set_ylabel("Score at Operating Cutoff")
  ax.set_title("Test Sensitivity & Specificity (Operating Cutoff)", fontweight="bold")
  ax.legend(loc="lower right")
  ax.grid(axis="y", linestyle="--", alpha=0.5)

  # 3. Parameter Count (Millions)
  ax = axes[1, 0]
  params_m = df["Parameters"] / 1e6
  bars3 = ax.bar(df["Model"], params_m, color=colors, alpha=0.85, edgecolor="black")
  ax.set_ylabel("Parameters (Millions)")
  ax.set_title("Model Parameter Footprint (Lower is Lighter)", fontweight="bold")
  ax.grid(axis="y", linestyle="--", alpha=0.5)
  for bar in bars3:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2.0, yval + (0.5 if yval > 1 else 0.1), f"{yval:.2f}M", ha="center", va="bottom", fontweight="bold")

  # 4. CPU Latency (ms) vs AUC (Efficiency Frontier)
  ax = axes[1, 1]
  for i, row in df.iterrows():
    ax.scatter(row["CPU_Latency_ms"], row["Test_AUC"], s=180, color=colors[i], edgecolors="black", linewidth=1.5, zorder=5)
    ax.annotate(row["Model"], (row["CPU_Latency_ms"] + 0.8, row["Test_AUC"] - 0.003), fontweight="bold")
  ax.set_xlabel("CPU Latency (ms / image, batch size 1)")
  ax.set_ylabel("Test ROC AUC")
  ax.set_title("Inference Latency vs Diagnostic Discrimination", fontweight="bold")
  ax.grid(True, linestyle="--", alpha=0.5)

  plt.tight_layout()
  plot_path = "results/model_comparison.png"
  plt.savefig(plot_path, dpi=200, bbox_inches="tight")
  plt.close()
  print(f"[Comparison] Comparison plot saved to: {plot_path}")


if __name__ == "__main__":
  main()
