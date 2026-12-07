from datetime import datetime
import json
import os


def extract_row(json_path, model_label, test_cohort_label, evaluation_mode):
  with open(json_path, "r") as f:
    d = json.load(f)

  m = d["metrics"]
  ci = d["bootstrap_95_ci"]
  cm = d["confusion_matrix"]
  triage = d.get("triage_distribution", {})

  return {
      "model": model_label,
      "test_cohort": test_cohort_label,
      "evaluation_mode": evaluation_mode,
      "samples_count": int(d["test_samples_count"]),
      "unique_patients_count": int(d["test_unique_patients_count"]),
      "pneumonia_cases": int(d["test_pneumonia_cases"]),
      "normal_cases": int(d["test_normal_cases"]),
      "t_low": float(d.get("t_low", d["operating_threshold"])),
      "t_high": float(d.get("t_high", d["operating_threshold"])),
      "operating_cutoff": float(d["operating_threshold"]),
      "band_empty": bool(triage.get("band_empty", d.get("band_empty", True))),
      "inconclusive_percentage": float(triage.get("inconclusive_percentage", 0.0)),
      "roc_auc": float(m["roc_auc"]),
      "roc_auc_95_ci": [float(ci["auc"]["ci_95_lower"]), float(ci["auc"]["ci_95_upper"])],
      "sensitivity_recall": float(m["sensitivity_recall"]),
      "recall_95_ci": [float(ci["recall"]["ci_95_lower"]), float(ci["recall"]["ci_95_upper"])],
      "specificity": float(m["specificity"]),
      "specificity_95_ci": [float(ci["specificity"]["ci_95_lower"]), float(ci["specificity"]["ci_95_upper"])],
      "precision": float(m["precision"]),
      "f1_score": float(m["f1_score"]),
      "f1_95_ci": [float(ci["f1"]["ci_95_lower"]), float(ci["f1"]["ci_95_upper"])],
      "confusion_matrix": cm,
      "triage_distribution": triage,
      "source_file": json_path,
  }


def main():
  rows = [
      extract_row(
          "results/test_metrics.json",
          "V1 DenseNet-121 (Pediatric-Only)",
          "Pediatric Test (Kermany)",
          "In-Domain",
      ),
      extract_row(
          "results/v2/zeroshot_pediatric_on_adult_test.json",
          "V1 DenseNet-121 (Pediatric-Only)",
          "Adult Test (RSNA >=18y)",
          "Zero-Shot Cross-Age Domain Shift",
      ),
      extract_row(
          "results/v2/unified_pediatric_test.json",
          "V2 Unified DenseNet-121 (Pediatric + Adult)",
          "Pediatric Test (Kermany)",
          "Unified Dual-Cohort (Cohort Cutoff)",
      ),
      extract_row(
          "results/v2/unified_adult_test.json",
          "V2 Unified DenseNet-121 (Pediatric + Adult)",
          "Adult Test (RSNA >=18y)",
          "Unified Dual-Cohort (Cohort Cutoff)",
      ),
      extract_row(
          "results/v2/unified_test_metrics.json",
          "V2 Unified DenseNet-121 (Pediatric + Adult)",
          "Combined Test (Pediatric + Adult)",
          "Unified Dual-Cohort (Overall Cutoff)",
      ),
  ]

  v1_adult_auc = rows[1]["roc_auc"]
  v2_adult_auc = rows[3]["roc_auc"]
  v1_adult_spec = rows[1]["specificity"]
  v2_adult_spec = rows[3]["specificity"]
  v1_ped_auc = rows[0]["roc_auc"]
  v2_ped_auc = rows[2]["roc_auc"]

  summary = {
      "timestamp": datetime.now().isoformat(),
      "title": "PneumoScan AI V2: Cross-Age Domain Shift & Unified Dual-Cohort Comparison",
      "comparisons": rows,
      "measured_deltas": {
          "adult_test_auc_gain": round(v2_adult_auc - v1_adult_auc, 4),
          "adult_test_specificity_gain_at_t_high": round(v2_adult_spec - v1_adult_spec, 4),
          "pediatric_test_auc_delta": round(v2_ped_auc - v1_ped_auc, 4),
      },
  }

  out_path = "results/v2/domain_shift_summary.json"
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)
  print(f"[Saved] {out_path}")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
