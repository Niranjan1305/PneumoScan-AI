import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append('app')
from engine import PneumoScanEngine

os.makedirs('results/error_analysis', exist_ok=True)
df = pd.read_csv('results/test_predictions.csv')
eng = PneumoScanEngine(config_path='configs/densenet121.yaml')

# 1. Subtype recall
print("=== SUBTYPE RECALL ANALYSIS ===")
for sub in ['BACTERIA', 'VIRUS']:
  sub_df = df[df['subtype'] == sub]
  rec_op = (sub_df['predicted_label'] == 1).mean()
  rec_05 = (sub_df['probability'] >= 0.5).mean()
  print(f"{sub} (N={len(sub_df)}):")
  print(f"  Recall @ 0.50 cutoff:   {rec_05:.4f} ({rec_05*100:.2f}%) [{int((sub_df['probability']>=0.5).sum())}/{len(sub_df)}]")
  print(f"  Recall @ 0.5672 cutoff: {rec_op:.4f} ({rec_op*100:.2f}%) [{int((sub_df['predicted_label']==1).sum())}/{len(sub_df)}]")

# 2. Extract error cases
# (a) False Negatives at 0.50 (12 cases) and 0.5672 (15 cases)
fn_df_05 = df[(df['true_label'] == 1) & (df['probability'] < 0.50)].reset_index(drop=True)
fn_df_op = df[(df['true_label'] == 1) & (df['probability'] < 0.5672)].reset_index(drop=True)

print(f"\n=== FALSE NEGATIVES AT 0.50 (N={len(fn_df_05)}) ===")
for idx, r in fn_df_05.iterrows():
  fn = os.path.basename(r['filepath'])
  print(f"  {idx+1:2d}. {fn:<38} | Patient: {r['patient']:<12} | Subtype: {r['subtype']:<8} | Prob: {r['probability']:.4f}")

# (b) False Positives at 0.50 (8 cases) and 0.5672 (7 cases)
fp_df_05 = df[(df['true_label'] == 0) & (df['probability'] >= 0.50)].reset_index(drop=True)
fp_df_op = df[(df['true_label'] == 0) & (df['probability'] >= 0.5672)].reset_index(drop=True)

print(f"\n=== FALSE POSITIVES AT 0.50 (N={len(fp_df_05)}) ===")
for idx, r in fp_df_05.iterrows():
  fn = os.path.basename(r['filepath'])
  print(f"  {idx+1:2d}. {fn:<38} | Patient: {r['patient']:<12} | Subtype: {r['subtype']:<8} | Prob: {r['probability']:.4f}")


# 3. Generate Grad-CAM++ Grids
def create_grid(cases_df, title, save_path, cols=4):
  n = len(cases_df)
  rows = (n + cols - 1) // cols
  fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.8))
  axes = np.array(axes).reshape(-1)

  for i in range(len(axes)):
    if i < n:
      row = cases_df.iloc[i]
      fp = row['filepath']
      if not os.path.exists(fp):
        fp = os.path.join('.', fp)
      with open(fp, 'rb') as f:
        img_bytes = f.read()
      res = eng.predict(img_bytes)
      overlay = res['overlay_image']
      axes[i].imshow(overlay)
      fname = os.path.basename(row['filepath'])
      short_fn = fname if len(fname) < 25 else fname[:22] + '...'
      axes[i].set_title(f"{short_fn}\n{row['subtype']} | P(pneu)={row['probability']:.2f}", fontsize=8)
      axes[i].axis('off')
    else:
      axes[i].axis('off')

  plt.suptitle(title, fontsize=13, fontweight='bold', y=0.99)
  plt.tight_layout()
  plt.savefig(save_path, dpi=200, bbox_inches='tight')
  plt.close()
  print(f"[Saved Grid] {save_path}")


create_grid(fn_df_05, "False Negatives Error Grid (Cutoff 0.50, N=12)", "results/error_analysis/false_negatives_grid.png", cols=4)
create_grid(fp_df_05, "False Positives Error Grid (Cutoff 0.50, N=8)", "results/error_analysis/false_positives_grid.png", cols=4)

if len(fn_df_op) > len(fn_df_05):
  create_grid(fn_df_op, "False Negatives Error Grid (Cutoff 0.5672, N=15)", "results/error_analysis/false_negatives_grid_operating.png", cols=5)
if len(fp_df_op) > 0:
  create_grid(fp_df_op, "False Positives Error Grid (Cutoff 0.5672, N=7)", "results/error_analysis/false_positives_grid_operating.png", cols=4)
