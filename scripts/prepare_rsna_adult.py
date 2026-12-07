import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
import re
import zipfile
import cv2
import numpy as np
import pandas as pd
import pydicom
from pydicom.pixels import apply_voi_lut
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def parse_dicom_age(age_val):
  """Parses DICOM PatientAge string into numeric years (float) or None."""
  if age_val is None:
    return None
  s = str(age_val).strip().upper()
  if not s:
    return None
  m = re.match(r"^(\d+(?:\.\d+)?)\s*([YMWD]?)$", s)
  if not m:
    return None
  num = float(m.group(1))
  unit = m.group(2) or "Y"
  if unit == "Y":
    return num
  if unit == "M":
    return num / 12.0
  if unit == "W":
    return num / 52.0
  if unit == "D":
    return num / 365.25
  return None


def dicom_to_uint8(ds):
  """Applies VOI LUT, handles MONOCHROME1 inversion, and scales cleanly to uint8."""
  arr = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
  photometric = str(ds.get("PhotometricInterpretation", "")).strip().upper()
  if photometric == "MONOCHROME1":
    arr = float(arr.max()) - arr
  mn = float(arr.min())
  mx = float(arr.max())
  if mx > mn:
    arr = ((arr - mn) / (mx - mn)) * 255.0
  else:
    arr = np.zeros_like(arr, dtype=np.float32)
  return np.clip(arr, 0, 255).astype(np.uint8)


def extract_rsna_zip_if_needed(rsna_dir, zip_path):
  """Extracts stage_2 CSVs and stage_2_train_images from zip if not already present."""
  labels_csv = os.path.join(rsna_dir, "stage_2_train_labels.csv")
  class_csv = os.path.join(rsna_dir, "stage_2_detailed_class_info.csv")
  train_dir = os.path.join(rsna_dir, "stage_2_train_images")

  have_csvs = os.path.exists(labels_csv) and os.path.exists(class_csv)
  have_train_dcms = os.path.isdir(train_dir) and any(
      fn.endswith(".dcm") for fn in os.listdir(train_dir)
  )
  if have_csvs and have_train_dcms:
    print(f"[RSNA Prepare] Using already extracted RSNA files in {rsna_dir}")
    return

  if not os.path.exists(zip_path):
    raise FileNotFoundError(
        f"Neither extracted RSNA files nor archive '{zip_path}' found."
    )

  print(f"[RSNA Prepare] Extracting stage_2 CSVs and stage_2_train_images from {zip_path}...")
  os.makedirs(rsna_dir, exist_ok=True)
  with zipfile.ZipFile(zip_path, "r") as zf:
    members = zf.namelist()
    targets = [
        m for m in members
        if m.endswith("stage_2_train_labels.csv")
        or m.endswith("stage_2_detailed_class_info.csv")
        or ("stage_2_train_images/" in m and m.endswith(".dcm"))
    ]
    print(f"[RSNA Prepare] Extracting {len(targets)} files (CSVs + train DICOMs)...")
    for m in tqdm(targets, desc="Extracting RSNA stage 2"):
      zf.extract(m, rsna_dir)


def process_single_patient(row_dict, train_img_dir, out_png_dir, png_size=512, overwrite=False):
  """Reads DICOM headers, filters Age >= 18, and converts pixels to cached PNG."""
  pid = row_dict["patientId"]
  dcm_path = os.path.join(train_img_dir, f"{pid}.dcm")
  if not os.path.exists(dcm_path):
    return {"status": "missing_dcm", "patientId": pid}

  ds = pydicom.dcmread(dcm_path)
  age_years = parse_dicom_age(ds.get("PatientAge", None))
  if age_years is None:
    return {"status": "missing_age", "patientId": pid}
  if age_years < 18.0:
    return {"status": "pediatric_excluded", "patientId": pid, "age_years": age_years}

  sex = str(ds.get("PatientSex", "UNKNOWN")).strip().upper() or "UNKNOWN"
  view_pos = str(ds.get("ViewPosition", "UNKNOWN")).strip().upper() or "UNKNOWN"
  dicom_pid = str(ds.get("PatientID", pid)).strip() or pid

  out_png_path = os.path.join(out_png_dir, f"{pid}.png")
  rel_path = os.path.relpath(out_png_path, start=".").replace("\\", "/")

  # Always read shape from DICOM metadata if skipping image write, or decode image
  if overwrite or not os.path.exists(out_png_path):
    img_u8 = dicom_to_uint8(ds)
    orig_h, orig_w = int(img_u8.shape[0]), int(img_u8.shape[1])
    if png_size > 0 and (orig_w != png_size or orig_h != png_size):
      img_resized = cv2.resize(img_u8, (png_size, png_size), interpolation=cv2.INTER_AREA)
    else:
      img_resized = img_u8
    cv2.imwrite(out_png_path, img_resized)
  else:
    orig_h = int(ds.get("Rows", 1024))
    orig_w = int(ds.get("Columns", 1024))

  return {
      "status": "adult_kept",
      "filepath": rel_path,
      "filename": f"{pid}.png",
      "patientId": pid,
      "patient_id": dicom_pid,
      "label": int(row_dict["label"]),
      "class_name": "PNEUMONIA" if int(row_dict["label"]) == 1 else "NORMAL",
      "detailed_class": row_dict["detailed_class"],
      "age_years": round(float(age_years), 2),
      "sex": sex,
      "view_position": view_pos,
      "orig_width": orig_w,
      "orig_height": orig_h,
      "png_size": int(png_size),
      "num_boxes": int(row_dict["num_boxes"]),
      "bboxes_json": row_dict["bboxes_json"],
  }


def main():
  parser = argparse.ArgumentParser(description="Prepare RSNA Adult (>=18y) CXR dataset and patient-aware splits.")
  parser.add_argument("--rsna_dir", type=str, default="data/rsna")
  parser.add_argument("--zip_path", type=str, default="data/rsna/rsna-pneumonia-detection-challenge.zip")
  parser.add_argument("--output_dir", type=str, default="data/rsna/processed_adult_png")
  parser.add_argument("--output_csv", type=str, default="data/rsna_adult_splits.csv")
  parser.add_argument("--summary_json", type=str, default="results/v2/rsna_dataset_summary.json")
  parser.add_argument("--png_size", type=int, default=512)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--workers", type=int, default=8)
  parser.add_argument("--overwrite", action="store_true")
  args = parser.parse_args()

  extract_rsna_zip_if_needed(args.rsna_dir, args.zip_path)

  labels_csv = os.path.join(args.rsna_dir, "stage_2_train_labels.csv")
  class_csv = os.path.join(args.rsna_dir, "stage_2_detailed_class_info.csv")
  train_img_dir = os.path.join(args.rsna_dir, "stage_2_train_images")

  labels_df = pd.read_csv(labels_csv)
  class_df = pd.read_csv(class_csv).drop_duplicates(subset=["patientId"])
  class_map = dict(zip(class_df["patientId"], class_df["class"]))

  # Aggregate multiple bounding boxes per patientId
  grouped_rows = []
  for pid, grp in labels_df.groupby("patientId", sort=True):
    target = int(grp["Target"].max())
    boxes = []
    if target == 1:
      for _, r in grp.iterrows():
        if pd.notna(r["x"]) and pd.notna(r["y"]) and pd.notna(r["width"]) and pd.notna(r["height"]):
          boxes.append([
              round(float(r["x"]), 2),
              round(float(r["y"]), 2),
              round(float(r["width"]), 2),
              round(float(r["height"]), 2),
          ])
    grouped_rows.append({
        "patientId": str(pid),
        "label": target,
        "detailed_class": str(class_map.get(pid, "Unknown")),
        "num_boxes": len(boxes),
        "bboxes_json": json.dumps(boxes),
    })

  print(f"[RSNA Prepare] Total unique patientIds in labels CSV: {len(grouped_rows)}")
  os.makedirs(args.output_dir, exist_ok=True)

  kept_records = []
  counts = {"adult_kept": 0, "pediatric_excluded": 0, "missing_age": 0, "missing_dcm": 0}

  with ThreadPoolExecutor(max_workers=args.workers) as ex:
    futures = [
        ex.submit(process_single_patient, row, train_img_dir, args.output_dir, args.png_size, args.overwrite)
        for row in grouped_rows
    ]
    for fut in tqdm(as_completed(futures), total=len(futures), desc="Filtering adults & caching PNGs"):
      res = fut.result()
      st = res["status"]
      counts[st] = counts.get(st, 0) + 1
      if st == "adult_kept":
        res.pop("status")
        kept_records.append(res)

  df = pd.DataFrame(kept_records).sort_values("patientId").reset_index(drop=True)
  print(f"[RSNA Prepare] DICOM Audit Counts: {counts}")
  print(f"[RSNA Prepare] Adult (>=18y) Images Kept: {len(df)} | Unique patient_id: {df['patient_id'].nunique()} | Unique patientId: {df['patientId'].nunique()}")

  # Patient-grouped stratified 70% / 15% / 15% split
  patient_meta = (
      df.groupby("patient_id", sort=True)
      .agg({"label": "max", "view_position": "first", "detailed_class": "first"})
      .reset_index()
  )
  patient_meta["strat_key"] = patient_meta["label"].astype(str) + "_" + patient_meta["view_position"].astype(str)
  vc = patient_meta["strat_key"].value_counts()
  rare_keys = set(vc[vc < 10].index)
  if rare_keys:
    patient_meta["strat_key"] = patient_meta.apply(
        lambda r: f"{r['label']}_OTHER" if r["strat_key"] in rare_keys else r["strat_key"],
        axis=1,
    )

  train_pids, temp_pids = train_test_split(
      patient_meta,
      test_size=0.30,
      stratify=patient_meta["strat_key"],
      random_state=args.seed,
  )
  val_pids, test_pids = train_test_split(
      temp_pids,
      test_size=0.50,
      stratify=temp_pids["strat_key"],
      random_state=args.seed,
  )

  split_map = {}
  for pid in train_pids["patient_id"]:
    split_map[pid] = "train"
  for pid in val_pids["patient_id"]:
    split_map[pid] = "val"
  for pid in test_pids["patient_id"]:
    split_map[pid] = "test"

  df["split"] = df["patient_id"].map(split_map)

  # Strict zero-overlap assertion
  train_p = set(df[df["split"] == "train"]["patient_id"])
  val_p = set(df[df["split"] == "val"]["patient_id"])
  test_p = set(df[df["split"] == "test"]["patient_id"])
  assert len(train_p & val_p) == 0, "Patient overlap train/val!"
  assert len(train_p & test_p) == 0, "Patient overlap train/test!"
  assert len(val_p & test_p) == 0, "Patient overlap val/test!"

  train_uuid = set(df[df["split"] == "train"]["patientId"])
  val_uuid = set(df[df["split"] == "val"]["patientId"])
  test_uuid = set(df[df["split"] == "test"]["patientId"])
  assert len(train_uuid & val_uuid) == 0 and len(train_uuid & test_uuid) == 0 and len(val_uuid & test_uuid) == 0

  os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
  df.to_csv(args.output_csv, index=False)

  print("\n=== RSNA Adult Split Distribution (Class) ===")
  class_ct = pd.crosstab(df["split"], df["class_name"], margins=True)
  print(class_ct)

  print("\n=== RSNA Adult Split Distribution (Detailed Class) ===")
  det_ct = pd.crosstab(df["split"], df["detailed_class"], margins=True)
  print(det_ct)

  print("\n=== RSNA Adult Split Distribution (ViewPosition) ===")
  view_ct = pd.crosstab(df["split"], df["view_position"], margins=True)
  print(view_ct)

  bbox_images = int((df["num_boxes"] > 0).sum())
  total_boxes = int(df["num_boxes"].sum())
  print(f"\n[RSNA Prepare] Images with Bounding Boxes: {bbox_images} / {len(df)} (Total Boxes: {total_boxes})")
  print(f"[RSNA Prepare] Patient overlap check passed: 0% overlap across train/val/test.")
  print(f"[RSNA Prepare] Saved manifest to: {args.output_csv}")

  # Save machine-readable summary JSON for V2 docs/backend
  per_split = {}
  for sp in ["train", "val", "test"]:
    sub = df[df["split"] == sp]
    per_split[sp] = {
        "total_images": int(len(sub)),
        "unique_patients": int(sub["patient_id"].nunique()),
        "pneumonia_cases": int((sub["label"] == 1).sum()),
        "normal_cases": int((sub["label"] == 0).sum()),
        "bbox_images": int((sub["num_boxes"] > 0).sum()),
        "total_boxes": int(sub["num_boxes"].sum()),
        "view_position_counts": {str(k): int(v) for k, v in sub["view_position"].value_counts().items()},
        "detailed_class_counts": {str(k): int(v) for k, v in sub["detailed_class"].value_counts().items()},
    }

  summary = {
      "timestamp": datetime.now().isoformat(),
      "seed": args.seed,
      "manifest_path": args.output_csv,
      "png_cache_dir": args.output_dir,
      "png_size": args.png_size,
      "dicom_audit_counts": counts,
      "adult_total_images": int(len(df)),
      "adult_unique_patients": int(df["patient_id"].nunique()),
      "age_min_years": float(df["age_years"].min()),
      "age_max_years": float(df["age_years"].max()),
      "age_mean_years": round(float(df["age_years"].mean()), 2),
      "total_bbox_images": bbox_images,
      "total_boxes": total_boxes,
      "view_position_totals": {str(k): int(v) for k, v in df["view_position"].value_counts().items()},
      "sex_totals": {str(k): int(v) for k, v in df["sex"].value_counts().items()},
      "splits": per_split,
  }
  os.makedirs(os.path.dirname(args.summary_json), exist_ok=True)
  with open(args.summary_json, "w") as f:
    json.dump(summary, f, indent=2)
  print(f"[RSNA Prepare] Saved dataset summary JSON to: {args.summary_json}")


if __name__ == "__main__":
  main()
