import argparse
from datetime import datetime
import json
import os
import random
import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
import yaml


def set_seed(seed=42):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)


class GradCAMPlusPlusDenseNet:

  def __init__(self, model, target_layer, device):
    self.model = model
    self.target_layer = target_layer
    self.device = device
    self.gradients = None
    self.activations = None
    self._register_hooks()

  def _register_hooks(self):
    def forward_hook(module, input, output):
      self.activations = output

    def backward_hook(module, grad_in, grad_out):
      self.gradients = grad_out[0]

    self.target_layer.register_forward_hook(forward_hook)
    self.target_layer.register_full_backward_hook(backward_hook)

  def generate(self, tensor, class_idx=1):
    self.model.zero_grad()
    tensor = tensor.clone().detach().requires_grad_(True)
    output = self.model(tensor)
    score = output[0, class_idx]
    score.backward()

    if self.gradients is None or self.activations is None:
      return np.zeros((224, 224), dtype=np.float32)

    grads = self.gradients[0]
    acts = self.activations[0]

    grads_2 = grads**2
    grads_3 = grads**3
    sum_acts = torch.sum(acts, dim=(1, 2), keepdim=True)
    denom = 2 * grads_2 + sum_acts * grads_3
    denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
    alpha = grads_2 / denom

    weights = torch.sum(alpha * F.relu(grads), dim=(1, 2), keepdim=True)
    cam = torch.sum(weights * acts, dim=0)
    cam = F.relu(cam).cpu().detach().numpy()

    cam = cv2.resize(cam, (224, 224))
    cam_min, cam_max = np.min(cam), np.max(cam)
    if cam_max - cam_min > 1e-6:
      cam = (cam - cam_min) / (cam_max - cam_min)
    else:
      cam = np.zeros_like(cam)
    return cam


def preprocess_image(full_path, crop_margin=0.05, clahe_clip=2.0, img_size=224):
  img = cv2.imread(full_path, cv2.IMREAD_GRAYSCALE)
  if img is None:
    img = np.zeros((img_size, img_size), dtype=np.uint8)

  h, w = img.shape
  top = int(h * crop_margin)
  bottom = int(h * (1.0 - crop_margin))
  left = int(w * crop_margin)
  right = int(w * (1.0 - crop_margin))
  if bottom > top and right > left:
    img = img[top:bottom, left:right]

  clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
  img = clahe.apply(img)
  img = cv2.resize(img, (img_size, img_size))

  tensor = np.stack([img] * 3, axis=-1).astype(np.float32) / 255.0
  tensor = (tensor - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
  tensor = torch.tensor(tensor, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
  return img, tensor


def main():
  set_seed(42)
  output_dir = "results/gradcam_correct"
  os.makedirs(output_dir, exist_ok=True)

  preds_csv = "results/test_predictions.csv"
  if not os.path.exists(preds_csv):
    raise FileNotFoundError(f"Predictions file not found at {preds_csv}. Run evaluate.py first.")

  df = pd.read_csv(preds_csv)
  correct_df = df[df["true_label"] == df["predicted_label"]].copy()

  # Sample 16 correct cases stratified across subtypes:
  # 6 Normal, 5 Bacteria, 5 Virus
  norm_samples = correct_df[correct_df["subtype"] == "NORMAL"].sample(n=6, random_state=42)
  bact_samples = correct_df[correct_df["subtype"] == "BACTERIA"].sample(n=5, random_state=42)
  vir_samples = correct_df[correct_df["subtype"] == "VIRUS"].sample(n=5, random_state=42)

  sample_16 = pd.concat([norm_samples, bact_samples, vir_samples]).reset_index(drop=True)

  # Load model
  device = torch.device("cpu")
  model = timm.create_model("densenet121", pretrained=False, num_classes=2)
  weights_path = "models/best_densenet.pth"
  if not os.path.exists(weights_path):
    raise FileNotFoundError(f"Checkpoint not found at {weights_path}")
  model.load_state_dict(torch.load(weights_path, map_location=device))
  model.to(device)
  model.eval()

  target_layer = model.features.denseblock4
  cam_gen = GradCAMPlusPlusDenseNet(model, target_layer, device)

  grid_tiles = []
  results_summary = []

  print("=" * 80)
  print("PNEUMOSCAN AI: GENERATING 16 CORRECT TEST PREDICTION GRAD-CAM++ OVERLAYS")
  print("=" * 80)
  print(f"{'Idx':<4} | {'Subtype':<10} | {'True':<5} | {'Pred':<5} | {'Prob':<8} | {'Patient ID':<12} | {'Filename'}")
  print("-" * 80)

  for idx, row in sample_16.iterrows():
    fp = row["filepath"]
    subtype = row["subtype"]
    true_label = int(row["true_label"])
    pred_label = int(row["predicted_label"])
    prob = float(row["probability"])
    pid = str(row["patient"])
    fname = os.path.basename(fp)

    clean_img, tensor = preprocess_image(fp)

    # For pneumonia (1), compute CAM for class 1 (pathological focus);
    # for normal (0), also compute CAM for class 1 to verify lack of localized focal activation
    cam = cam_gen.generate(tensor, class_idx=1)

    # Convert grayscale base to BGR
    img_bgr = cv2.cvtColor(clean_img, cv2.COLOR_GRAY2BGR)

    # Convert CAM to heatmap
    heatmap = (cam * 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Blend
    overlay = cv2.addWeighted(img_bgr, 0.65, heatmap_bgr, 0.35, 0)

    # Add header banner with metadata
    banner = np.zeros((40, 224, 3), dtype=np.uint8)
    banner[:] = (30, 30, 30)
    label_str = f"CORRECT [{subtype}]"
    prob_str = f"p(pneu)={prob:.3f}"
    color = (80, 220, 80) if true_label == 0 else (60, 60, 240)
    cv2.putText(banner, label_str, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    cv2.putText(banner, prob_str, (6, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)

    tile = np.vstack([banner, overlay])

    # Save individual
    safe_fname = fname.replace(".jpeg", "").replace(".jpg", "").replace(".png", "")
    single_out_path = os.path.join(output_dir, f"correct_{idx+1:02d}_{subtype}_{safe_fname}.png")
    cv2.imwrite(single_out_path, tile)

    grid_tiles.append(tile)
    results_summary.append({
        "sample_index": idx + 1,
        "filename": fname,
        "patient_id": pid,
        "subtype": subtype,
        "true_label": true_label,
        "predicted_label": pred_label,
        "pneumonia_probability": prob,
        "saved_path": single_out_path,
    })

    print(f"{idx+1:<4} | {subtype:<10} | {true_label:<5} | {pred_label:<5} | {prob:<8.4f} | {pid:<12} | {fname}")

  # Build 4x4 grid
  rows = []
  for r in range(4):
    row_tiles = grid_tiles[r * 4 : (r + 1) * 4]
    rows.append(np.hstack(row_tiles))
  grid = np.vstack(rows)

  grid_path = os.path.join(output_dir, "gradcam_correct_grid_4x4.png")
  cv2.imwrite(grid_path, grid)
  print("-" * 80)
  print(f"[Saved] 16 individual Grad-CAM++ overlays saved to: {output_dir}/")
  print(f"[Saved] 4x4 composite summary grid saved to: {grid_path}")
  print("=" * 80)

  manifest_path = os.path.join(output_dir, "manifest.json")
  with open(manifest_path, "w") as f_m:
    json.dump(results_summary, f_m, indent=2)


if __name__ == "__main__":
  main()
