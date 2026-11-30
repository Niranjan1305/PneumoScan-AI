import io
import json
import os
import cv2
import numpy as np
import pydicom
import timm
import torch
import torch.nn.functional as F
from PIL import Image
import yaml


class PneumoScanEngine:

  def __init__(self, config_path="configs/densenet121.yaml", device="cpu"):
    self.device = torch.device(device)
    self.config_path = config_path

    # 1. Load Config if exists
    if os.path.exists(config_path):
      with open(config_path, "r") as f:
        self.cfg = yaml.safe_load(f)
    else:
      self.cfg = {
          "model": {
              "name": "densenet121",
              "pretrained": False,
              "num_classes": 2,
              "weights_path": "models/best_densenet.pth",
          },
          "dataset": {"img_size": 224, "crop_margin": 0.05, "clahe_clip": 2.0},
      }

    # 2. Read thresholds strictly from results/thresholds.json if present
    thresholds_path = "results/thresholds.json"
    self.missing_thresholds = False
    self.band_empty = False
    if os.path.exists(thresholds_path):
      with open(thresholds_path, "r") as f:
        t_data = json.load(f)
        self.t_low = float(t_data["t_low"])
        self.t_high = float(t_data["t_high"])
        self.band_empty = bool(t_data.get("band_empty", self.t_low >= self.t_high))
        self.thresholds_source = thresholds_path
    else:
      self.missing_thresholds = True
      self.t_low = 0.25
      self.t_high = 0.75
      self.band_empty = False
      self.thresholds_source = "default_fallback (run scripts/tune_thresholds.py to update)"
      print("\n" + "=" * 78)
      print("🚨 [PNEUMOSCAN WARNING] MISSING THRESHOLDS FILE: results/thresholds.json")
      print("   Using fallback uncalibrated thresholds [T_low=0.25, T_high=0.75].")
      print("   Clinical triage sensitivity/specificity guarantees CANNOT be met.")
      print("   Run 'python scripts/tune_thresholds.py' to calibrate thresholds.")
      print("=" * 78 + "\n")

    # 3. Model weights
    weights_path = self.cfg["model"].get("weights_path", "models/best_densenet.pth")
    model_name = self.cfg["model"].get("name", "densenet121")
    num_classes = self.cfg["model"].get("num_classes", 2)

    has_custom_weights = os.path.exists(weights_path)
    self.missing_checkpoint = not has_custom_weights
    self.model = timm.create_model(
        model_name,
        pretrained=(not has_custom_weights),
        num_classes=num_classes,
    )
    if has_custom_weights:
      self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
      self.weights_source = weights_path
    else:
      self.weights_source = "ImageNet_pretrained_baseline"
      print("\n" + "=" * 78)
      print(f"🚨 [PNEUMOSCAN WARNING] MISSING TRAINED CHECKPOINT: {weights_path}")
      print("   Using raw ImageNet pretrained weights with an untrained 2-class head.")
      print("   Predictions and Grad-CAM++ maps will NOT be clinically accurate!")
      print("   Train the model using 'python scripts/train.py' before deploying.")
      print("=" * 78 + "\n")

    self.model.to(self.device)
    self.model.eval()

    # Target the final dense block for Grad-CAM++
    self.target_layer = self.model.features.denseblock4
    self.gradients = None
    self.activations = None
    self._register_hooks()

  def show_ui_banners(self):
    """Renders visible warning banners in Streamlit UI if thresholds or weights are missing."""
    try:
      import streamlit as st
      from streamlit.runtime.scriptrunner import get_script_run_ctx
      if get_script_run_ctx() is None:
        return

      if self.missing_checkpoint:
        st.error(
            "🚨 **CRITICAL WARNING: Trained Model Checkpoint Missing!**\n\n"
            f"Expected weights at `{self.cfg['model'].get('weights_path', 'models/best_densenet.pth')}` were not found. "
            "PneumoScan is currently operating on an **untrained ImageNet baseline** with random classification weights. "
            "Predictions and Grad-CAM++ saliency maps are **NOT clinically valid**. "
            "Please train or provide the checkpoint before clinical triage."
        )
      if self.missing_thresholds:
        st.warning(
            "⚠️ **WARNING: Calibrated Thresholds Missing (`results/thresholds.json`)!**\n\n"
            "Using uncalibrated default fallback thresholds `[T_low=0.25, T_high=0.75]`. "
            "Operating bands have not been tuned against validation ROC curves. "
            "Please run `python scripts/tune_thresholds.py` to establish calibrated thresholds."
        )
      elif self.t_low >= self.t_high or getattr(self, "band_empty", False):
        st.info(
            "ℹ️ **Dual-threshold band not needed:** Validation tuning determined that a single operating cutoff "
            f"({self.t_high:.4f}) achieves both target recall and target specificity. Dual-threshold band is empty (`band_empty: true`)."
        )
    except Exception:
      pass

  def _register_hooks(self):

    def forward_hook(module, input, output):
      self.activations = output

    def backward_hook(module, grad_in, grad_out):
      self.gradients = grad_out[0]

    self.target_layer.register_forward_hook(forward_hook)
    self.target_layer.register_full_backward_hook(backward_hook)

  def preprocess_image(self, file_bytes, is_dicom=False):
    crop_margin = self.cfg.get("dataset", {}).get("crop_margin", 0.05)
    clahe_clip = self.cfg.get("dataset", {}).get("clahe_clip", 2.0)
    img_size = self.cfg.get("dataset", {}).get("img_size", 224)

    if is_dicom:
      ds = pydicom.dcmread(io.BytesIO(file_bytes))
      arr = ds.pixel_array.astype(np.float32)
      raw = ((arr - arr.min()) / (arr.max() - arr.min() + 1e-6) * 255).astype(np.uint8)
    else:
      nparr = np.frombuffer(file_bytes, np.uint8)
      raw = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
      if raw is None:
        pil_img = Image.open(io.BytesIO(file_bytes)).convert("L")
        raw = np.array(pil_img)

    h, w = raw.shape
    top = int(h * crop_margin)
    bottom = int(h * (1.0 - crop_margin))
    left = int(w * crop_margin)
    right = int(w * (1.0 - crop_margin))
    if bottom > top and right > left:
      cropped = raw[top:bottom, left:right]
    else:
      cropped = raw

    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    enhanced = clahe.apply(cropped)
    resized = cv2.resize(enhanced, (img_size, img_size))

    tensor = np.stack([resized] * 3, axis=-1).astype(np.float32) / 255.0
    tensor = (tensor - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = torch.tensor(tensor, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(self.device)

    return raw, resized, tensor

  def generate_cam_plus_plus(self, tensor, class_idx=1):
    tensor = tensor.clone().detach().requires_grad_(True)
    output = self.model(tensor)
    score = output[0, class_idx]

    self.model.zero_grad()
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

  def predict(self, file_bytes, is_dicom=False):
    raw_img, resized_img, tensor = self.preprocess_image(file_bytes, is_dicom)

    with torch.no_grad():
      logits = self.model(tensor)
      probs = F.softmax(logits, dim=1).cpu().numpy()[0]
      pneumonia_prob = float(probs[1])

    is_single_cutoff = (self.t_low >= self.t_high) or getattr(self, "band_empty", False)

    if is_single_cutoff:
      # Single cutoff triage: NO Inconclusive / Uncertain tier
      if pneumonia_prob >= self.t_high:
        tier = "ELEVATED_SCORE"
        badge = "🔴 Elevated Score (Model output, requires radiologist review)"
        color = "#ef4444"
        recommendation = "Model output indicates an elevated probability score above operating cutoff. Screening aid only; does not confirm clinical diagnosis or specific pathology. Requires radiologist review."
      else:
        tier = "LOW_SCORE"
        badge = "🟢 Low Score (Model output, requires radiologist review)"
        color = "#22c55e"
        recommendation = "Model output falls below operating cutoff. Screening aid only; does not rule out pathology. Requires standard radiologist review and clinical correlation."
    else:
      if pneumonia_prob > self.t_high:
        tier = "ELEVATED_SCORE"
        badge = "🔴 Elevated Score (Model output, requires radiologist review)"
        color = "#ef4444"
        recommendation = "Model output indicates an elevated probability score above operating cutoff. Screening aid only; does not confirm clinical diagnosis or specific pathology. Requires radiologist review."
      elif pneumonia_prob < self.t_low:
        tier = "LOW_SCORE"
        badge = "🟢 Low Score (Model output, requires radiologist review)"
        color = "#22c55e"
        recommendation = "Model output falls below operating cutoff. Screening aid only; does not rule out pathology. Requires standard radiologist review and clinical correlation."
      else:
        tier = "BORDERLINE"
        badge = "🟡 Borderline Score (Model output, requires radiologist review)"
        color = "#eab308"
        recommendation = "Model output is in the indeterminate band. Screening aid only; priority radiologist review and clinical correlation required."

    cam = self.generate_cam_plus_plus(tensor, class_idx=1)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    base_rgb = cv2.cvtColor(resized_img, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(base_rgb, 0.65, heatmap, 0.35, 0)

    return {
        "tier": tier,
        "badge": badge,
        "color": color,
        "probability": pneumonia_prob,
        "normal_probability": float(probs[0]),
        "t_low": self.t_low,
        "t_high": self.t_high,
        "is_single_cutoff": is_single_cutoff,
        "band_empty": is_single_cutoff,
        "operating_band_display": (
            f"Single Cutoff: {self.t_high:.3f} (band not needed)"
            if is_single_cutoff
            else f"Operating Band: T_low={self.t_low:.3f}, T_high={self.t_high:.3f}"
        ),
        "recommendation": recommendation,
        "original_image": base_rgb,
        "overlay_image": overlay,
        "heatmap": heatmap,
        "weights_source": self.weights_source,
        "thresholds_source": self.thresholds_source,
    }
