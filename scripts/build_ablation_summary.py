from datetime import datetime
import json
import os
import pandas as pd


def load_ablation_arm(json_path, variant_id, loss_fn, clahe_label):
  with open(json_path, "r") as f:
    d = json.load(f)

  m = d["metrics"]
  ci = d["bootstrap_95_ci"]
  cm = d["confusion_matrix"]

  return {
      "Variant": variant_id,
      "Loss_Function": loss_fn,
      "CLAHE": clahe_label,
      "Operating_Cutoff": float(d["operating_threshold"]),
      "Test_AUC": float(m["roc_auc"]),
      "AUC_95_CI": f"[{ci['auc']['ci_95_lower']:.4f}, {ci['auc']['ci_95_upper']:.4f}]",
      "AUC_Lower": float(ci["auc"]["ci_95_lower"]),
      "AUC_Upper": float(ci["auc"]["ci_95_upper"]),
      "Test_Recall": float(m["sensitivity_recall"]),
      "Recall_95_CI": f"[{ci['recall']['ci_95_lower']:.4f}, {ci['recall']['ci_95_upper']:.4f}]",
      "Test_Specificity": float(m["specificity"]),
      "Specificity_95_CI": f"[{ci['specificity']['ci_95_lower']:.4f}, {ci['specificity']['ci_95_upper']:.4f}]",
      "Test_F1": float(m["f1_score"]),
      "F1_95_CI": f"[{ci['f1']['ci_95_lower']:.4f}, {ci['f1']['ci_95_upper']:.4f}]",
      "TN": int(cm["true_negatives"]),
      "FP": int(cm["false_positives"]),
      "FN": int(cm["false_negatives"]),
      "TP": int(cm["true_positives"]),
      "Source_File": json_path,
  }


def main():
  comp_df = pd.read_csv("results/comparison.csv")
  base_row = comp_df[comp_df["Model"] == "EfficientNet-B0"].iloc[0]

  # Parse baseline CI bounds from comparison.csv string "[lo, hi]"
  auc_ci_str = str(base_row["AUC_95_CI"]).strip("[]")
  auc_lo, auc_hi = [float(x.strip()) for x in auc_ci_str.split(",")]

  # Also read baseline confusion matrix from results/comparison/efficientnet_b0_confusion_matrix.json
  cm_base_path = "results/comparison/efficientnet_b0_confusion_matrix.json"
  with open(cm_base_path, "r") as f:
    cm_base = json.load(f)

  baseline_entry = {
      "Variant": "Baseline (Focal Loss + CLAHE)",
      "Loss_Function": "Focal (alpha=0.35, gamma=2.0)",
      "CLAHE": "Yes (clip=2.0)",
      "Operating_Cutoff": float(base_row["Operating_Cutoff"]),
      "Test_AUC": float(base_row["Test_AUC"]),
      "AUC_95_CI": str(base_row["AUC_95_CI"]),
      "AUC_Lower": auc_lo,
      "AUC_Upper": auc_hi,
      "Test_Recall": float(base_row["Test_Recall"]),
      "Recall_95_CI": str(base_row["Recall_95_CI"]),
      "Test_Specificity": float(base_row["Test_Specificity"]),
      "Specificity_95_CI": str(base_row["Specificity_95_CI"]),
      "Test_F1": float(base_row["Test_F1"]),
      "F1_95_CI": str(base_row["F1_95_CI"]),
      "TN": int(cm_base["true_negatives"]),
      "FP": int(cm_base["false_positives"]),
      "FN": int(cm_base["false_negatives"]),
      "TP": int(cm_base["true_positives"]),
      "Source_File": "results/comparison.csv",
  }

  arm1_entry = load_ablation_arm(
      "results/ablations/effnet_b0_weighted_bce_test.json",
      "Arm 1 (Weighted BCE + CLAHE)",
      "Weighted BCE/CE (class0=1.0, class1=0.3802)",
      "Yes (clip=2.0)",
  )

  arm2_entry = load_ablation_arm(
      "results/ablations/effnet_b0_focal_no_clahe_test.json",
      "Arm 2 (Focal Loss + No CLAHE)",
      "Focal (alpha=0.35, gamma=2.0)",
      "No (clahe_clip=0.0)",
  )

  entries = [baseline_entry, arm1_entry, arm2_entry]
  os.makedirs("results/ablations", exist_ok=True)

  csv_cols = [
      "Variant",
      "Loss_Function",
      "CLAHE",
      "Operating_Cutoff",
      "Test_AUC",
      "AUC_95_CI",
      "Test_Recall",
      "Recall_95_CI",
      "Test_Specificity",
      "Specificity_95_CI",
      "Test_F1",
      "F1_95_CI",
      "TN",
      "FP",
      "FN",
      "TP",
  ]
  df_out = pd.DataFrame(entries)
  csv_path = "results/ablations/ablation_summary.csv"
  df_out[csv_cols].to_csv(csv_path, index=False)

  summary_json = {
      "timestamp": datetime.now().isoformat(),
      "backbone": "efficientnet_b0",
      "seed": 42,
      "evaluation_split": "test",
      "test_samples_count": 961,
      "unique_patients_count": 463,
      "variants": entries,
  }
  json_path = "results/ablations/ablation_summary.json"
  with open(json_path, "w") as f:
    json.dump(summary_json, f, indent=2)

  print(f"[Saved] {csv_path}")
  print(f"[Saved] {json_path}")
  print(df_out[csv_cols].to_string(index=False))


if __name__ == "__main__":
  main()
