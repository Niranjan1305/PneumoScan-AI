import argparse
from datetime import datetime
import json
import math
import os
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from tqdm import tqdm


class GradCAMPlusPlusExtractor:
  """Grad-CAM++ extractor matching app/engine.py DenseNet-121 denseblock4 hooks."""

  def __init__(self, weights_path, device):
    self.device = device
    self.model = timm.create_model("densenet121", pretrained=False, num_classes=2)
    self.model.load_state_dict(torch.load(weights_path, map_location=device))
    self.model.to(device)
    self.model.eval()

    self.activations = None
    self.gradients = None
    target_layer = self.model.features.denseblock4
    target_layer.register_forward_hook(self._forward_hook)
    target_layer.register_full_backward_hook(self._backward_hook)

  def _forward_hook(self, module, inputs, output):
    self.activations = output

  def _backward_hook(self, module, grad_in, grad_out):
    self.gradients = grad_out[0]

  def compute_cam_224(self, tensor, class_idx=1):
    tensor = tensor.clone().detach().requires_grad_(True)
    output = self.model(tensor)
    probs = F.softmax(output.detach(), dim=1)[0, 1].item()
    score = output[0, class_idx]

    self.model.zero_grad()
    score.backward()

    grads = self.gradients[0]
    acts = self.activations[0]

    grads_2 = grads ** 2
    grads_3 = grads ** 3
    sum_acts = torch.sum(acts, dim=(1, 2), keepdim=True)
    denom = 2.0 * grads_2 + sum_acts * grads_3
    denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
    alpha = grads_2 / denom

    weights = torch.sum(alpha * F.relu(grads), dim=(1, 2), keepdim=True)
    cam = torch.sum(weights * acts, dim=0)
    cam = F.relu(cam).cpu().detach().numpy()

    cam = cv2.resize(cam, (224, 224))
    cam_min, cam_max = float(np.min(cam)), float(np.max(cam))
    if cam_max - cam_min > 1e-6:
      cam = (cam - cam_min) / (cam_max - cam_min)
    else:
      cam = np.zeros((224, 224), dtype=np.float32)
    return cam, float(probs)


def preprocess_for_model(img_path, img_size=224, crop_margin=0.05, clahe_clip=2.0):
  """Applies identical 5% border crop + CLAHE + resize preprocessing as train/engine."""
  raw = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
  if raw is None:
    raise FileNotFoundError(f"Image not found: {img_path}")

  h, w = raw.shape[:2]
  top = int(h * crop_margin)
  bottom = int(h * (1.0 - crop_margin))
  left = int(w * crop_margin)
  right = int(w * (1.0 - crop_margin))

  if bottom > top and right > left:
    cropped = raw[top:bottom, left:right]
  else:
    top, bottom, left, right = 0, h, 0, w
    cropped = raw

  if clahe_clip > 0:
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    cropped = clahe.apply(cropped)

  resized = cv2.resize(cropped, (img_size, img_size))
  tensor = np.stack([resized] * 3, axis=-1).astype(np.float32) / 255.0
  tensor = (tensor - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
  tensor = torch.tensor(tensor, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
  return raw, (top, bottom, left, right), tensor


def map_cam_to_original(cam_224, raw_shape, crop_bounds_png, orig_w, orig_h):
  """Maps 224x224 Grad-CAM++ back into original (orig_h, orig_w) coordinates accounting for 5% crop."""
  h_png, w_png = raw_shape
  top_png, bottom_png, left_png, right_png = crop_bounds_png

  scale_y = float(orig_h) / float(h_png)
  scale_x = float(orig_w) / float(w_png)

  orig_top = int(round(top_png * scale_y))
  orig_bottom = int(round(bottom_png * scale_y))
  orig_left = int(round(left_png * scale_x))
  orig_right = int(round(right_png * scale_x))

  crop_w = max(1, orig_right - orig_left)
  crop_h = max(1, orig_bottom - orig_top)

  cam_cropped = cv2.resize(cam_224, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
  cam_orig = np.zeros((orig_h, orig_w), dtype=np.float32)
  cam_orig[orig_top:orig_bottom, orig_left:orig_right] = cam_cropped
  return cam_orig


def build_gt_mask(boxes, orig_w, orig_h):
  mask = np.zeros((orig_h, orig_w), dtype=bool)
  for x, y, w, h in boxes:
    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(orig_w, int(round(x + w)))
    y2 = min(orig_h, int(round(y + h)))
    if x2 > x1 and y2 > y1:
      mask[y1:y2, x1:x2] = True
  return mask


def point_to_boxes_distance(px, py, boxes):
  """Exact minimum Euclidean distance from (px, py) to any ground-truth box."""
  best = float("inf")
  for x, y, w, h in boxes:
    dx = max(x - px, 0.0, px - (x + w))
    dy = max(y - py, 0.0, py - (y + h))
    dist = math.hypot(dx, dy)
    if dist < best:
      best = dist
  return best


def compute_mask_iou(pred_mask, gt_mask):
  inter = int(np.logical_and(pred_mask, gt_mask).sum())
  union = int(np.logical_or(pred_mask, gt_mask).sum())
  return float(inter / union) if union > 0 else 0.0


def evaluate_model_localization(extractor, pos_df, device, desc):
  pg_strict_hits = []
  pg_tol15_hits = []
  ious_050 = []
  ious_065 = []
  per_case_records = []

  for idx, row in tqdm(pos_df.iterrows(), total=len(pos_df), desc=desc):
    boxes = json.loads(row["bboxes_json"])
    if not boxes:
      continue
    orig_w = int(row["orig_width"])
    orig_h = int(row["orig_height"])

    raw, crop_bounds, tensor = preprocess_for_model(row["filepath"])
    cam_224, prob = extractor.compute_cam_224(tensor.to(device), class_idx=1)
    cam_orig = map_cam_to_original(cam_224, raw.shape[:2], crop_bounds, orig_w, orig_h)

    peak_y, peak_x = np.unravel_index(np.argmax(cam_orig), cam_orig.shape)
    dist = point_to_boxes_distance(float(peak_x), float(peak_y), boxes)

    strict_hit = int(dist == 0.0)
    tol15_hit = int(dist <= 15.0)

    gt_mask = build_gt_mask(boxes, orig_w, orig_h)
    iou_050 = compute_mask_iou(cam_orig >= 0.50, gt_mask)
    iou_065 = compute_mask_iou(cam_orig >= 0.65, gt_mask)

    pg_strict_hits.append(strict_hit)
    pg_tol15_hits.append(tol15_hit)
    ious_050.append(iou_050)
    ious_065.append(iou_065)

    per_case_records.append({
        "patientId": str(row["patientId"]),
        "filepath": str(row["filepath"]),
        "view_position": str(row.get("view_position", "UNKNOWN")),
        "num_boxes": int(len(boxes)),
        "prob": round(prob, 4),
        "strict_hit": strict_hit,
        "tol15_hit": tol15_hit,
        "iou_050": iou_050,
        "iou_065": iou_065,
        "peak_xy": [int(peak_x), int(peak_y)],
    })

  n = len(pg_strict_hits)
  metrics = {
      "evaluated_positive_cases": n,
      "pointing_game_accuracy_strict_pct": round(float(np.mean(pg_strict_hits)) * 100.0, 2),
      "pointing_game_strict_hits": int(np.sum(pg_strict_hits)),
      "pointing_game_accuracy_15px_pct": round(float(np.mean(pg_tol15_hits)) * 100.0, 2),
      "pointing_game_15px_hits": int(np.sum(pg_tol15_hits)),
      "mean_iou_at_0_50": round(float(np.mean(ious_050)), 4),
      "median_iou_at_0_50": round(float(np.median(ious_050)), 4),
      "mean_iou_at_0_65": round(float(np.mean(ious_065)), 4),
      "median_iou_at_0_65": round(float(np.median(ious_065)), 4),
  }
  return metrics, per_case_records


def render_overlay_with_boxes(raw_png, cam_orig, boxes, orig_w, orig_h, peak_xy=None):
  """Creates RGB overlay in orig_w x orig_h resized cleanly to 512x512 with green GT boxes."""
  img_orig = cv2.resize(raw_png, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
  base_rgb = cv2.cvtColor(img_orig, cv2.COLOR_GRAY2RGB)
  heatmap = cv2.applyColorMap(np.uint8(255 * np.clip(cam_orig, 0, 1)), cv2.COLORMAP_JET)
  heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
  overlay = cv2.addWeighted(base_rgb, 0.65, heatmap, 0.35, 0)

  for x, y, w, h in boxes:
    x1, y1 = int(round(x)), int(round(y))
    x2, y2 = int(round(x + w)), int(round(y + h))
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 6)

  if peak_xy is not None:
    cv2.drawMarker(overlay, (peak_xy[0], peak_xy[1]), (255, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=30, thickness=4)

  return cv2.resize(overlay, (512, 512), interpolation=cv2.INTER_AREA)


def save_comparison_grid(pos_df, v1_records, v2_records, v1_ext, v2_ext, device, out_png):
  """Saves 4 representative test comparisons: GT Boxes (green) vs V1 Zero-Shot vs V2 Unified Grad-CAM++."""
  df_v2 = pd.DataFrame(v2_records)
  df_v1 = pd.DataFrame(v1_records)
  merged = df_v2.merge(df_v1, on="patientId", suffixes=("_v2", "_v1"))

  # Pick 4 representative cases:
  # 1. Bilateral (>=2 boxes) V2 strict hit with highest IoU@0.50
  # 2. Single-box PA V2 strict hit with high IoU@0.50
  # 3. Case where V2 hit strictly and V1 missed (localization gain)
  # 4. Single-box AP V2 hit with moderate/good IoU
  chosen_pids = []

  bilat = merged[(merged["num_boxes_v2"] >= 2) & (merged["strict_hit_v2"] == 1)].sort_values("iou_050_v2", ascending=False)
  if len(bilat) > 0:
    chosen_pids.append(bilat.iloc[0]["patientId"])

  pa_hit = merged[(merged["num_boxes_v2"] == 1) & (merged["view_position_v2"] == "PA") & (merged["strict_hit_v2"] == 1) & (~merged["patientId"].isin(chosen_pids))].sort_values("iou_050_v2", ascending=False)
  if len(pa_hit) > 0:
    chosen_pids.append(pa_hit.iloc[0]["patientId"])

  v2_gain = merged[(merged["strict_hit_v2"] == 1) & (merged["strict_hit_v1"] == 0) & (~merged["patientId"].isin(chosen_pids))].sort_values("iou_050_v2", ascending=False)
  if len(v2_gain) > 0:
    chosen_pids.append(v2_gain.iloc[0]["patientId"])

  ap_hit = merged[(merged["view_position_v2"] == "AP") & (merged["strict_hit_v2"] == 1) & (~merged["patientId"].isin(chosen_pids))].sort_values("iou_050_v2", ascending=False)
  if len(ap_hit) > 0:
    chosen_pids.append(ap_hit.iloc[0]["patientId"])

  while len(chosen_pids) < 4:
    rem = merged[~merged["patientId"].isin(chosen_pids)]
    if len(rem) == 0:
      break
    chosen_pids.append(rem.iloc[0]["patientId"])

  fig, axes = plt.subplots(4, 3, figsize=(13, 17))
  fig.suptitle("PneumoScan AI V2: Quantitative Grad-CAM++ Localization vs. Radiologist GT Boxes", fontsize=14, fontweight="bold", y=0.992)

  for r_idx, pid in enumerate(chosen_pids):
    row = pos_df[pos_df["patientId"] == pid].iloc[0]
    boxes = json.loads(row["bboxes_json"])
    orig_w, orig_h = int(row["orig_width"]), int(row["orig_height"])

    raw, crop_bounds, tensor = preprocess_for_model(row["filepath"])
    cam_v1, prob_v1 = v1_ext.compute_cam_224(tensor.to(device))
    cam_v2, prob_v2 = v2_ext.compute_cam_224(tensor.to(device))

    cam_orig_v1 = map_cam_to_original(cam_v1, raw.shape[:2], crop_bounds, orig_w, orig_h)
    cam_orig_v2 = map_cam_to_original(cam_v2, raw.shape[:2], crop_bounds, orig_w, orig_h)

    m_row = merged[merged["patientId"] == pid].iloc[0]

    # Column 0: Original Radiograph + Green GT Boxes
    orig_rgb = cv2.cvtColor(cv2.resize(raw, (orig_w, orig_h)), cv2.COLOR_GRAY2RGB)
    for x, y, w, h in boxes:
      cv2.rectangle(orig_rgb, (int(round(x)), int(round(y))), (int(round(x + w)), int(round(y + h))), (0, 255, 0), 6)
    orig_disp = cv2.resize(orig_rgb, (512, 512), interpolation=cv2.INTER_AREA)

    ov_v1 = render_overlay_with_boxes(raw, cam_orig_v1, boxes, orig_w, orig_h, peak_xy=m_row["peak_xy_v1"])
    ov_v2 = render_overlay_with_boxes(raw, cam_orig_v2, boxes, orig_w, orig_h, peak_xy=m_row["peak_xy_v2"])

    axes[r_idx, 0].imshow(orig_disp)
    axes[r_idx, 0].set_title(f"GT Boxes ({len(boxes)} box, {row['view_position']}, Age {int(row['age_years'])})\nID: {pid[:8]}...", fontsize=9.5, fontweight="bold")
    axes[r_idx, 1].imshow(ov_v1)
    axes[r_idx, 1].set_title(f"V1 Pediatric-Only (Zero-Shot)\nHit={bool(m_row['strict_hit_v1'])}, IoU@0.5={m_row['iou_050_v1']:.3f}, p={prob_v1:.2f}", fontsize=9.5)
    axes[r_idx, 2].imshow(ov_v2)
    axes[r_idx, 2].set_title(f"V2 Unified (Pediatric+Adult)\nHit={bool(m_row['strict_hit_v2'])}, IoU@0.5={m_row['iou_050_v2']:.3f}, p={prob_v2:.2f}", fontsize=9.5, fontweight="bold")

    for c_idx in range(3):
      axes[r_idx, c_idx].axis("off")

  plt.tight_layout()
  os.makedirs(os.path.dirname(out_png), exist_ok=True)
  plt.savefig(out_png, dpi=200, bbox_inches="tight")
  plt.close()
  print(f"[Saved] Localization comparison grid saved to: {out_png}")


def main():
  parser = argparse.ArgumentParser(description="Quantitative Grad-CAM++ Localization Benchmark on RSNA Adult Test Set.")
  parser.add_argument("--manifest", type=str, default="data/rsna_adult_splits.csv")
  parser.add_argument("--v1_weights", type=str, default="models/best_densenet.pth")
  parser.add_argument("--v2_weights", type=str, default="models/v2/densenet_unified.pth")
  parser.add_argument("--out_json", type=str, default="results/v2/gradcam_localization_metrics.json")
  parser.add_argument("--out_png", type=str, default="results/v2/gradcam_localization_samples.png")
  parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
  args = parser.parse_args()

  device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
  print(f"[Localization Benchmark] Device: {device}")

  df = pd.read_csv(args.manifest)
  pos_df = df[(df["split"] == "test") & (df["label"] == 1) & (df["num_boxes"] > 0)].reset_index(drop=True)
  print(f"[Localization Benchmark] Positive RSNA Adult Test Radiographs with GT Boxes: {len(pos_df)} (Total Boxes: {int(pos_df['num_boxes'].sum())})")

  v1_ext = GradCAMPlusPlusExtractor(args.v1_weights, device)
  v2_ext = GradCAMPlusPlusExtractor(args.v2_weights, device)

  print("\n--- Evaluating V1 Pediatric-Only (Zero-Shot) Grad-CAM++ Localization ---")
  v1_metrics, v1_records = evaluate_model_localization(v1_ext, pos_df, device, desc="V1 Zero-Shot Grad-CAM++")

  print("\n--- Evaluating V2 Unified (Pediatric+Adult) Grad-CAM++ Localization ---")
  v2_metrics, v2_records = evaluate_model_localization(v2_ext, pos_df, device, desc="V2 Unified Grad-CAM++")

  save_comparison_grid(pos_df, v1_records, v2_records, v1_ext, v2_ext, device, args.out_png)

  result = {
      "timestamp": datetime.now().isoformat(),
      "dataset_manifest": args.manifest,
      "evaluation_split": "test",
      "positive_bbox_cases_evaluated": len(pos_df),
      "total_ground_truth_boxes": int(pos_df["num_boxes"].sum()),
      "coordinate_mapping": "224x224 Grad-CAM++ bilinearly unresized to 5%-cropped window inside original DICOM resolution",
      "v1_pediatric_zeroshot": {
          "weights_path": args.v1_weights,
          **v1_metrics,
      },
      "v2_unified_dual_cohort": {
          "weights_path": args.v2_weights,
          **v2_metrics,
      },
      "localization_deltas": {
          "pointing_game_strict_gain_pct": round(v2_metrics["pointing_game_accuracy_strict_pct"] - v1_metrics["pointing_game_accuracy_strict_pct"], 2),
          "pointing_game_15px_gain_pct": round(v2_metrics["pointing_game_accuracy_15px_pct"] - v1_metrics["pointing_game_accuracy_15px_pct"], 2),
          "mean_iou_0_50_gain": round(v2_metrics["mean_iou_at_0_50"] - v1_metrics["mean_iou_at_0_50"], 4),
          "mean_iou_0_65_gain": round(v2_metrics["mean_iou_at_0_65"] - v1_metrics["mean_iou_at_0_65"], 4),
      },
  }

  os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
  with open(args.out_json, "w") as f:
    json.dump(result, f, indent=2)
  print(f"[Saved] Localization metrics written to: {args.out_json}")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
