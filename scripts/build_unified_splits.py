import os
import pandas as pd


def main():
  ped_csv = "data/patient_aware_splits.csv"
  adult_csv = "data/rsna_adult_splits.csv"
  out_csv = "data/unified_splits.csv"

  ped_df = pd.read_csv(ped_csv)
  adult_df = pd.read_csv(adult_csv)

  ped_norm = pd.DataFrame({
      "filepath": ped_df["filepath"],
      "filename": ped_df["filename"],
      "cohort": "pediatric",
      "patient_id": "ped_" + ped_df["patient_id"].astype(str),
      "orig_patient_id": ped_df["patient_id"].astype(str),
      "label": ped_df["label"].astype(int),
      "class_name": ped_df["class_name"],
      "detailed_class": ped_df["subtype"],
      "age_years": pd.NA,
      "sex": "UNKNOWN",
      "view_position": "UNKNOWN",
      "num_boxes": 0,
      "bboxes_json": "[]",
      "split": ped_df["split"],
  })

  adult_norm = pd.DataFrame({
      "filepath": adult_df["filepath"],
      "filename": adult_df["filename"],
      "cohort": "adult",
      "patient_id": "adult_" + adult_df["patient_id"].astype(str),
      "orig_patient_id": adult_df["patient_id"].astype(str),
      "label": adult_df["label"].astype(int),
      "class_name": adult_df["class_name"],
      "detailed_class": adult_df["detailed_class"],
      "age_years": adult_df["age_years"],
      "sex": adult_df["sex"],
      "view_position": adult_df["view_position"],
      "num_boxes": adult_df["num_boxes"].astype(int),
      "bboxes_json": adult_df["bboxes_json"],
      "split": adult_df["split"],
  })

  unified = pd.concat([ped_norm, adult_norm], ignore_index=True)

  # Verify zero patient leakage across train/val/test
  train_p = set(unified[unified["split"] == "train"]["patient_id"])
  val_p = set(unified[unified["split"] == "val"]["patient_id"])
  test_p = set(unified[unified["split"] == "test"]["patient_id"])
  assert len(train_p & val_p) == 0, "Patient overlap train/val!"
  assert len(train_p & test_p) == 0, "Patient overlap train/test!"
  assert len(val_p & test_p) == 0, "Patient overlap val/test!"

  unified.to_csv(out_csv, index=False)
  print(f"[Unified Splits] Saved {len(unified)} rows ({unified['patient_id'].nunique()} unique patients) to: {out_csv}")
  print("\n=== Unified Split x Cohort Distribution ===")
  print(pd.crosstab([unified["split"], unified["cohort"]], unified["class_name"], margins=True))


if __name__ == "__main__":
  main()
