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
    if os.path.exists(thresholds_path):
      with open(thresholds_path, "r") as f:
        t_data = json.load(f)
        self.t_low = float(t_data["t_low"])
        self.t_high = float(t_data["t_high"])
        self.thresholds_source = thresholds_path
    else:
      self.t_low = 0.25
      self.t_high = 0.75
      self.thresholds_source = "default_fallback (run scripts/tune_thresholds.py to update)"

    # 3. Model weights
    weights_path = self.cfg["model"].get("weights_path", "models/best_densenet.pth")
    model_name = self.cfg["model"].get("name", "densenet121")
    num_classes = self.cfg["model"].get("num_classes", 2)

    has_custom_weights = os.path.exists(weights_path)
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

    self.model.to(self.device)
    self.model.eval()

    # Target the final dense block for Grad-CAM++
    self.target_layer = self.model.features.denseblock4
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

    if pneumonia_prob > self.t_high:
      tier = "PNEUMONIA_DETECTED"
      badge = "🔴 Pneumonia Detected"
      color = "#ef4444"
      recommendation = "High probability of pulmonary infiltrate/consolidation. Immediate radiologist referral recommended."
    elif pneumonia_prob < self.t_low:
      tier = "NORMAL"
      badge = "🟢 Normal"
      color = "#22c55e"
      recommendation = "Clear lung parenchyma with no focal opacities detected. Routine outpatient follow-up."
    else:
      tier = "UNCERTAIN"
      badge = "🟡 Inconclusive / Borderline"
      color = "#eab308"
      recommendation = "Ambiguous lung opacity signals. Priority clinical correlation and human specialist review required."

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
        "recommendation": recommendation,
        "original_image": base_rgb,
        "overlay_image": overlay,
        "heatmap": heatmap,
        "weights_source": self.weights_source,
        "thresholds_source": self.thresholds_source,
    }
