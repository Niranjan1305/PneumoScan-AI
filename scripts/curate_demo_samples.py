import os
import shutil
import pandas as pd

def curate_samples():
    df = pd.read_csv("data/patient_aware_splits.csv")
    test_df = df[df["split"] == "test"]
    
    out_dir = "demo_samples"
    os.makedirs(out_dir, exist_ok=True)
    
    # Select 5 normal, 5 bacteria, 5 virus from test split
    normal_samples = test_df[test_df["subtype"] == "NORMAL"].head(5)
    bacteria_samples = test_df[test_df["subtype"] == "BACTERIA"].head(5)
    virus_samples = test_df[test_df["subtype"] == "VIRUS"].head(5)
    
    selected = pd.concat([normal_samples, bacteria_samples, virus_samples])
    
    copied = []
    for idx, row in selected.iterrows():
        ext = os.path.splitext(row["filename"])[1]
        new_name = f"DEMO_{row['subtype']}_P{row['patient_id']}{ext}"
        dst_path = os.path.join(out_dir, new_name)
        shutil.copy(row["filepath"], dst_path)
        copied.append({
            "demo_filename": new_name,
            "original_filename": row["filename"],
            "ground_truth_class": row["class_name"],
            "subtype": row["subtype"],
            "patient_id": row["patient_id"]
        })
        print(f"Copied {new_name} (Ground truth: {row['class_name']} / {row['subtype']})")
        
    demo_df = pd.DataFrame(copied)
    demo_df.to_csv(os.path.join(out_dir, "manifest.csv"), index=False)
    print(f"\nSuccessfully populated {len(demo_df)} demo samples in {out_dir}/")

if __name__ == "__main__":
    curate_samples()
