import os
import re
from glob import glob
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def build_patient_aware_splits(data_dir="data/chest_xray", output_csv="data/patient_aware_splits.csv"):
    pattern = re.compile(r"^(NORMAL|BACTERIA|VIRUS)-(\d+)-(\d+)\.(jpeg|jpg)$", re.IGNORECASE)
    
    files = glob(os.path.join(data_dir, "**", "*.jpeg"), recursive=True) + \
            glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True)
    
    records = []
    for f in files:
        base = os.path.basename(f)
        m = pattern.match(base)
        if not m:
            print(f"Warning: file {base} did not match pattern!")
            continue
            
        subtype = m.group(1).upper()
        pid = m.group(2)
        img_num = m.group(3)
        binary_label = 0 if subtype == "NORMAL" else 1
        class_name = "NORMAL" if subtype == "NORMAL" else "PNEUMONIA"
        
        # Store relative forward-slash path so it works across Windows, Colab, and Kaggle
        rel_path = os.path.relpath(f, start=".").replace("\\", "/")
        records.append({
            "filepath": rel_path,
            "filename": base,
            "subtype": subtype,
            "class_name": class_name,
            "label": binary_label,
            "patient_id": pid,
            "img_num": img_num
        })
        
    df = pd.DataFrame(records).drop_duplicates(subset=["filepath"])
    print(f"=== Dataset Summary ===")
    print(f"Total Images: {len(df)}")
    print(f"Total Unique Patients: {df['patient_id'].nunique()}")
    print("\nImages per class:")
    print(df['class_name'].value_counts())
    print("\nImages per subtype:")
    print(df['subtype'].value_counts())
    
    # 1. First split: 70% Train, 30% Temp (Val + Test) grouped by patient_id
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(gss1.split(df, groups=df["patient_id"]))
    
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()
    
    # 2. Second split: Split Temp into 15% Val and 15% Test grouped by patient_id
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df["patient_id"]))
    
    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()
    
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    
    final_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    
    # Verify zero patient overlap
    train_p = set(train_df["patient_id"])
    val_p = set(val_df["patient_id"])
    test_p = set(test_df["patient_id"])
    
    overlap_tv = train_p.intersection(val_p)
    overlap_tt = train_p.intersection(test_p)
    overlap_vt = val_p.intersection(test_p)
    
    assert len(overlap_tv) == 0, f"Patient leakage between train and val: {overlap_tv}"
    assert len(overlap_tt) == 0, f"Patient leakage between train and test: {overlap_tt}"
    assert len(overlap_vt) == 0, f"Patient leakage between val and test: {overlap_vt}"
    
    print("\nPatient overlap check passed: 0% patient leakage across all splits!")
    print("\nSplit Distribution (Images):")
    print(pd.crosstab(final_df["split"], final_df["class_name"], margins=True))
    
    print("\nSplit Distribution (Unique Patients):")
    p_dist = final_df.groupby("split")["patient_id"].nunique()
    print(p_dist)
    
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    final_df.to_csv(output_csv, index=False)
    print(f"\nManifest successfully saved to: {output_csv}")
    return final_df


if __name__ == "__main__":
    build_patient_aware_splits()
