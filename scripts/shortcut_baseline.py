from datetime import datetime
import json
import os
import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


def extract_stats(img):
  h, w = img.shape

  # 1. Whole image features
  m_whole = float(np.mean(img)) / 255.0
  s_whole = float(np.std(img)) / 255.0
  hist_whole, _ = np.histogram(img, bins=32, range=(0, 256))
  hist_whole = (hist_whole.astype(np.float32) / (img.size + 1e-6)).tolist()
  feat_whole = [m_whole, s_whole] + hist_whole

  # 2. Outer 10% border ring features
  top = int(h * 0.10)
  bottom = int(h * 0.90)
  left = int(w * 0.10)
  right = int(w * 0.90)

  mask = np.ones((h, w), dtype=bool)
  mask[top:bottom, left:right] = False
  border_pixels = img[mask]

  m_border = float(np.mean(border_pixels)) / 255.0
  s_border = float(np.std(border_pixels)) / 255.0
  hist_border, _ = np.histogram(border_pixels, bins=32, range=(0, 256))
  hist_border = (hist_border.astype(np.float32) / (border_pixels.size + 1e-6)).tolist()
  feat_border = [m_border, s_border] + hist_border

  return feat_whole, feat_border


def main():
  manifest_path = 'data/patient_aware_splits.csv'
  assert os.path.exists(manifest_path), f'Manifest not found: {manifest_path}'
  df = pd.read_csv(manifest_path)

  print('=== PneumoScan Dataset Shortcut Analysis (No Deep Learning) ===')
  print(f'Total samples in manifest: {len(df)}')
  print(f"Splits distribution: {df['split'].value_counts().to_dict()}")

  features_whole = []
  features_border = []
  labels = []
  splits = []

  cache_file = 'results/shortcut_features_cache.npz'
  if os.path.exists(cache_file):
    print(f'Loading cached features from {cache_file}...')
    cached = np.load(cache_file)
    features_whole = cached['features_whole']
    features_border = cached['features_border']
    labels = cached['labels']
    splits = cached['splits']
  else:
    print('\nExtracting simple image statistics (mean, std, 32-bin hist) for all images...')
    for idx, row in tqdm(df.iterrows(), total=len(df), desc='Extracting Stats'):
      fp = row['filepath']
      if not os.path.exists(fp):
        fp = os.path.join('.', fp)
      img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
      if img is None:
        img = np.zeros((224, 224), dtype=np.uint8)

      fw, fb = extract_stats(img)
      features_whole.append(fw)
      features_border.append(fb)
      labels.append(int(row['label']))
      splits.append(row['split'])

    features_whole = np.array(features_whole, dtype=np.float32)
    features_border = np.array(features_border, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    splits = np.array(splits)
    os.makedirs('results', exist_ok=True)
    np.savez_compressed(
        cache_file,
        features_whole=features_whole,
        features_border=features_border,
        labels=labels,
        splits=splits,
    )

  # Train / Val / Test masks
  train_mask = splits == 'train'
  val_mask = splits == 'val'
  test_mask = splits == 'test'

  y_train = labels[train_mask]
  y_val = labels[val_mask]
  y_test = labels[test_mask]

  # Widened log-scale C grid: [0.01 ... 10000]
  c_candidates = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]

  # --- (a) WHOLE IMAGE STATISTICS ---
  scaler_w = StandardScaler()
  X_train_w = scaler_w.fit_transform(features_whole[train_mask])
  X_val_w = scaler_w.transform(features_whole[val_mask])
  X_test_w = scaler_w.transform(features_whole[test_mask])

  best_c_w = None
  best_val_auc_w = -1.0
  best_model_w = None

  for C in c_candidates:
    clf = LogisticRegression(C=C, max_iter=1000, random_state=42)
    clf.fit(X_train_w, y_train)
    val_probs = clf.predict_proba(X_val_w)[:, 1]
    val_auc = float(roc_auc_score(y_val, val_probs))
    if val_auc > best_val_auc_w:
      best_val_auc_w = val_auc
      best_c_w = C
      best_model_w = clf

  # Single test evaluation
  test_probs_w = best_model_w.predict_proba(X_test_w)[:, 1]
  test_auc_w = float(roc_auc_score(y_test, test_probs_w))

  # --- (b) OUTER 10% BORDER RING STATISTICS ---
  scaler_b = StandardScaler()
  X_train_b = scaler_b.fit_transform(features_border[train_mask])
  X_val_b = scaler_b.transform(features_border[val_mask])
  X_test_b = scaler_b.transform(features_border[test_mask])

  best_c_b = None
  best_val_auc_b = -1.0
  best_model_b = None

  for C in c_candidates:
    clf = LogisticRegression(C=C, max_iter=1000, random_state=42)
    clf.fit(X_train_b, y_train)
    val_probs = clf.predict_proba(X_val_b)[:, 1]
    val_auc = float(roc_auc_score(y_val, val_probs))
    if val_auc > best_val_auc_b:
      best_val_auc_b = val_auc
      best_c_b = C
      best_model_b = clf

  # Single test evaluation
  test_probs_b = best_model_b.predict_proba(X_test_b)[:, 1]
  test_auc_b = float(roc_auc_score(y_test, test_probs_b))

  results_summary = {
      'timestamp': datetime.now().isoformat(),
      'description': 'Linear Logistic Regression shortcut baseline trained strictly on simple non-deep-learning image statistics',
      'feature_dimensions': 34,  # 1 mean + 1 std + 32-bin intensity histogram
      'sample_counts': {
          'train': int(len(y_train)),
          'val': int(len(y_val)),
          'test': int(len(y_test)),
      },
      'whole_image_baseline': {
          'tuned_hyperparameter_C': best_c_w,
          'val_roc_auc': round(best_val_auc_w, 4),
          'test_roc_auc': round(test_auc_w, 4),
      },
      'outer_10pct_border_ring_baseline': {
          'tuned_hyperparameter_C': best_c_b,
          'val_roc_auc': round(best_val_auc_b, 4),
          'test_roc_auc': round(test_auc_b, 4),
      },
      'densenet121_reference_test_roc_auc': 0.9967,
  }

  out_path = 'results/shortcut_stats_baseline.json'
  os.makedirs('results', exist_ok=True)
  with open(out_path, 'w') as f:
    json.dump(results_summary, f, indent=2)

  print(f'\n[Saved] Shortcut baseline results written to: {out_path}')
  print('\n' + '=' * 75)
  print('DATASET SHORTCUT ANALYSIS RESULTS (Non-Deep-Learning Logistic Regression)')
  print('=' * 75)
  print(f"{'Feature Source':<32} | {'Tuned C':<10} | {'Val ROC-AUC':<12} | {'Test ROC-AUC':<12}")
  print('-' * 75)
  print(f"{'(a) Whole Image (34 stats)':<32} | {best_c_w:<10} | {best_val_auc_w:<12.4f} | {test_auc_w:<12.4f}")
  print(f"{'(b) Outer 10% Border Ring (34 stats)':<32} | {best_c_b:<10} | {best_val_auc_b:<12.4f} | {test_auc_b:<12.4f}")
  print('-' * 75)
  print(f"{'Reference: DenseNet-121 Deep Net':<32} | {'N/A':<10} | {'0.9959':<12} | {'0.9967':<12}")
  print('=' * 75 + '\n')


if __name__ == '__main__':
  main()
