import io
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import cv2
import numpy as np
import pandas as pd
try:
  import onnxruntime as ort
except ImportError:
  ort = None
import pydicom
try:
  from pydicom.pixels import apply_voi_lut
except ImportError:
  from pydicom.pixel_data_handlers.util import apply_voi_lut
import torch
import torch.nn.functional as F
from PIL import Image
import yaml

# Ensure project root is importable for scripts.models
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
  sys.path.insert(0, _PROJECT_ROOT)

from scripts.models import create_model

DISCLAIMER_CORE = "Model output, requires radiologist review"
FULL_DISCLAIMER = (
    "Model output, requires radiologist review. "
    "Screening aid only; does not provide definitive medical diagnosis."
)

# Strict non-PHI DICOM allowlist (patient-identifying fields such as
# PatientName, PatientID, PatientBirthDate, PatientAddress, InstitutionName,
# ReferringPhysicianName, AccessionNumber are never copied or returned).
SAFE_DICOM_TAGS = ("PatientAge", "PatientSex", "ViewPosition", "Modality", "PhotometricInterpretation")

LUNG_ZONE_NAMES = [
    "Right Upper",
    "Right Mid",
    "Right Lower",
    "Left Upper",
    "Left Mid",
    "Left Lower",
]


def parse_dicom_age_years(age_raw: Optional[str]) -> Optional[float]:
  """Parses standard DICOM AS age strings (e.g. '045Y', '018M', '006W', '010D') into years."""
  if not age_raw:
    return None
  s = str(age_raw).strip().upper()
  m = re.match(r"^(\d+(?:\.\d+)?)\s*([YMWD]?)$", s)
  if not m:
    return None
  val = float(m.group(1))
  unit = m.group(2) or "Y"
  if unit == "Y":
    return round(val, 3)
  if unit == "M":
    return round(val / 12.0, 3)
  if unit == "W":
    return round(val / 52.1429, 3)
  if unit == "D":
    return round(val / 365.25, 3)
  return None


def _load_json_safe(path: str) -> Optional[Dict[str, Any]]:
  if path and os.path.exists(path):
    with open(path, "r", encoding="utf-8") as f:
      return json.load(f)
  return None


def _logits_to_pos_probs_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
  scaled = logits.astype(np.float64) / float(temperature)
  scaled -= np.max(scaled, axis=1, keepdims=True)
  exps = np.exp(scaled)
  return (exps / np.sum(exps, axis=1, keepdims=True))[:, 1]


def _map_threshold_for_temp(uncal_threshold: float, temperature: float) -> float:
  if abs(temperature - 1.0) < 1e-6:
    return float(uncal_threshold)
  c = min(max(float(uncal_threshold), 1e-7), 1.0 - 1e-7)
  logit_c = math.log(c / (1.0 - c))
  return float(1.0 / (1.0 + math.exp(-logit_c / float(temperature))))


def _load_comparison_lookup(csv_path: str = "results/comparison.csv") -> Dict[str, Dict[str, Any]]:
  """Loads verified V1 benchmark metrics & operating cutoffs strictly from results/comparison.csv."""
  if not os.path.exists(csv_path):
    return {}
  df = pd.read_csv(csv_path)
  lookup: Dict[str, Dict[str, Any]] = {}
  for _, row in df.iterrows():
    rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.to_dict().items()}
    lookup[str(rec.get("Model", "")).strip()] = rec
  return lookup


def _resolve_target_layer(model: torch.nn.Module, arch_name: str):
  """Returns the final spatial convolutional layer for Grad-CAM++ across architectures."""
  arch = arch_name.lower().replace("-", "_")
  if arch == "densenet121":
    return model.features.denseblock4
  if arch == "efficientnet_b0":
    return model.conv_head
  if arch == "resnet50":
    return model.layer4
  if arch in ("custom_cnn", "custom_small_cnn", "customcnn"):
    # Block 4 Conv2d before AdaptiveAvgPool2d (shape 1x256x28x28)
    return model.features[12]
  raise ValueError(f"Unsupported architecture for Grad-CAM++ target layer: {arch_name}")


def compute_lung_zone_activations(cam_224: np.ndarray) -> Dict[str, float]:
  """Computes normalized Grad-CAM++ activation shares across 6 radiological lung zones.

  Standard chest X-ray orientation: image-left corresponds to Patient Right,
  image-right corresponds to Patient Left.
  """
  h, w = cam_224.shape[:2]
  h1 = h // 3
  h2 = (2 * h) // 3
  w_mid = w // 2

  raw_energy = {
      "Right Upper": float(np.sum(cam_224[0:h1, 0:w_mid])),
      "Right Mid": float(np.sum(cam_224[h1:h2, 0:w_mid])),
      "Right Lower": float(np.sum(cam_224[h2:h, 0:w_mid])),
      "Left Upper": float(np.sum(cam_224[0:h1, w_mid:w])),
      "Left Mid": float(np.sum(cam_224[h1:h2, w_mid:w])),
      "Left Lower": float(np.sum(cam_224[h2:h, w_mid:w])),
  }
  total = sum(raw_energy.values())
  if total <= 1e-8:
    even = round(1.0 / len(LUNG_ZONE_NAMES), 4)
    return {z: even for z in LUNG_ZONE_NAMES}

  return {z: round(val / total, 4) for z, val in raw_energy.items()}


def classify_confidence_tier(prob_mean: float, uncertainty_std: float, cutoff: float) -> str:
  """Classifies epistemic + boundary confidence tier from TTA stats and operating cutoff."""
  dist = abs(prob_mean - cutoff)
  if uncertainty_std >= 0.06 or dist <= 0.08:
    return "Uncertain — Priority Radiologist Review"
  if uncertainty_std < 0.03 and dist > 0.15:
    return "High Confidence"
  return "Moderate Confidence"


class _CachedModelEntry:
  """Holds a loaded model, Grad-CAM++ hooks, and inference lock."""

  def __init__(self, model_id: str, arch_name: str, weights_path: str, device: torch.device):
    self.model_id = model_id
    self.arch_name = arch_name
    self.weights_path = weights_path
    self.device = device
    self.lock = threading.Lock()
    self.activations = None
    self.gradients = None

    has_weights = bool(weights_path and os.path.exists(weights_path))
    self.missing_checkpoint = not has_weights
    self.model = create_model(arch_name, pretrained=(not has_weights), num_classes=2)
    if has_weights:
      state_dict = torch.load(weights_path, map_location=device, weights_only=True)
      self.model.load_state_dict(state_dict)
      self.weights_source = weights_path
    else:
      self.weights_source = "ImageNet_pretrained_baseline"

    self.model.to(device)
    self.model.eval()
    self.target_layer = _resolve_target_layer(self.model, arch_name)
    self._register_hooks()

  def _register_hooks(self):
    def forward_hook(module, inp, out):
      self.activations = out

    def backward_hook(module, grad_in, grad_out):
      self.gradients = grad_out[0]

    self.target_layer.register_forward_hook(forward_hook)
    self.target_layer.register_full_backward_hook(backward_hook)


class PneumoScanEngine:
  """Clinical multi-model inference engine with DICOM ingestion, auto-cohort routing,

  5-pass TTA epistemic uncertainty estimation, and 6-zone Grad-CAM++ localization.
  """

  def __init__(
      self,
      config_path: str = "configs/v2_densenet_unified.yaml",
      device: str = "cpu",
      default_model_id: Optional[str] = None,
  ):
    self.device = torch.device(device)
    self.config_path = config_path

    if config_path and os.path.exists(config_path):
      with open(config_path, "r", encoding="utf-8") as f:
        self.cfg = yaml.safe_load(f)
    else:
      self.cfg = {
          "model": {
              "name": "densenet121",
              "pretrained": False,
              "num_classes": 2,
              "weights_path": "models/v2/densenet_unified.pth",
          },
          "dataset": {"img_size": 224, "crop_margin": 0.05, "clahe_clip": 2.0},
      }

    if default_model_id is not None:
      self.default_model_id = default_model_id
    elif config_path and "v2_densenet_unified" in config_path:
      self.default_model_id = "densenet_unified"
    elif config_path and "densenet121" in config_path:
      self.default_model_id = "densenet121"
    else:
      self.default_model_id = "densenet_unified"

    self._model_cache: Dict[str, _CachedModelEntry] = {}
    self._onnx_cache: Dict[str, Any] = {}
    self._registry: Dict[str, Dict[str, Any]] = {}
    self._unified_thresholds: Optional[Dict[str, Any]] = None
    self._calibration_params: Optional[Dict[str, Any]] = _load_json_safe("models/v3/calibration_params.json")
    self._build_registry()

    # Load default model cleanly on startup; other models lazy-load on demand
    default_entry = self._get_or_load_model(self.default_model_id)
    default_spec = self._registry[self.default_model_id]
    self.model = default_entry.model
    self.target_layer = default_entry.target_layer
    self.weights_source = default_entry.weights_source
    self.missing_checkpoint = default_entry.missing_checkpoint
    self.thresholds_source = default_spec["thresholds_source"]
    self.missing_thresholds = default_spec["missing_thresholds"]
    self.t_low = float(default_spec["t_low"])
    self.t_high = float(default_spec["t_high"])
    self.band_empty = bool(default_spec["band_empty"])

  def _build_registry(self):
    """Builds multi-model registry dynamically from results/v2/unified_thresholds.json,

    results/thresholds.json, results/comparison.csv, and results/v2/*.json.
    """
    comp = _load_comparison_lookup("results/comparison.csv")
    unified_th = _load_json_safe("results/v2/unified_thresholds.json")
    self._unified_thresholds = unified_th
    v1_th = _load_json_safe("results/thresholds.json")

    v2_overall = _load_json_safe("results/v2/unified_test_metrics.json")
    v2_adult = _load_json_safe("results/v2/unified_adult_test.json")
    v2_ped = _load_json_safe("results/v2/unified_pediatric_test.json")
    v3_cal = self._calibration_params

    if unified_th is not None:
      u_t_low = float(unified_th["t_low"])
      u_t_high = float(unified_th["t_high"])
      u_band_empty = bool(unified_th.get("band_empty", u_t_low >= u_t_high))
      u_th_source = "results/v2/unified_thresholds.json"
      u_missing_th = False
    else:
      u_t_low, u_t_high, u_band_empty = 0.25, 0.75, False
      u_th_source = "default_fallback"
      u_missing_th = True

    self._registry["densenet_unified"] = {
        "model_id": "densenet_unified",
        "architecture": "densenet121",
        "display_name": "V2 Unified DenseNet-121 (Pediatric + Adult)",
        "cohort_scope": "Pediatric + Adult (Dual-Cohort)",
        "weights_path": "models/v2/densenet_unified.pth",
        "onnx_fp32_path": "models/v3/densenet_unified_fp32.onnx",
        "thresholds_source": u_th_source,
        "missing_thresholds": u_missing_th,
        "t_low": u_t_low,
        "t_high": u_t_high,
        "operating_cutoff": u_t_high,
        "band_empty": u_band_empty,
        "supports_cohort_routing": True,
        "cohort_thresholds": unified_th.get("cohorts", {}) if unified_th else {},
        "calibration_temperatures": v3_cal.get("temperatures", {}) if v3_cal else {},
        "benchmark_metrics": {
            "combined_test_auc": v2_overall.get("roc_auc") if v2_overall else None,
            "adult_test_auc": v2_adult.get("roc_auc") if v2_adult else None,
            "pediatric_test_auc": v2_ped.get("roc_auc") if v2_ped else None,
            "val_roc_auc": unified_th.get("val_roc_auc") if unified_th else None,
        },
    }

    # V1 DenseNet-121
    dn_comp = comp.get("DenseNet-121", {})
    if v1_th is not None:
      d_t_low = float(v1_th["t_low"])
      d_t_high = float(v1_th["t_high"])
      d_band_empty = bool(v1_th.get("band_empty", d_t_low >= d_t_high))
      d_th_source = "results/thresholds.json"
      d_missing_th = False
    elif "Operating_Cutoff" in dn_comp:
      c = float(dn_comp["Operating_Cutoff"])
      d_t_low, d_t_high, d_band_empty = c, c, True
      d_th_source = "results/comparison.csv"
      d_missing_th = False
    else:
      d_t_low, d_t_high, d_band_empty = 0.25, 0.75, False
      d_th_source = "default_fallback"
      d_missing_th = True

    self._registry["densenet121"] = {
        "model_id": "densenet121",
        "architecture": "densenet121",
        "display_name": "V1 DenseNet-121 (Pediatric-Only)",
        "cohort_scope": "Pediatric (V1 Kermany)",
        "weights_path": "models/best_densenet.pth",
        "thresholds_source": d_th_source,
        "missing_thresholds": d_missing_th,
        "t_low": d_t_low,
        "t_high": d_t_high,
        "operating_cutoff": d_t_high,
        "band_empty": d_band_empty,
        "supports_cohort_routing": False,
        "benchmark_metrics": dn_comp,
    }

    # Additional V1 Architectures from results/comparison.csv
    extra_specs = [
        ("efficientnet_b0", "efficientnet_b0", "V1 EfficientNet-B0", "models/best_efficientnet_b0.pth", "models/v3/efficientnet_b0_fp32.onnx", "EfficientNet-B0"),
        ("resnet50", "resnet50", "V1 ResNet-50", "models/best_resnet50.pth", None, "ResNet-50"),
        ("custom_cnn", "custom_cnn", "V1 Custom Small CNN", "models/best_custom_cnn.pth", None, "Custom Small CNN"),
    ]
    for model_id, arch, display_name, w_path, onnx_path, csv_key in extra_specs:
      row_metrics = comp.get(csv_key, {})
      if "Operating_Cutoff" in row_metrics:
        cutoff = float(row_metrics["Operating_Cutoff"])
        th_src = "results/comparison.csv"
        miss_th = False
      else:
        cutoff = 0.5
        th_src = "default_fallback"
        miss_th = True
      self._registry[model_id] = {
          "model_id": model_id,
          "architecture": arch,
          "display_name": display_name,
          "cohort_scope": "Pediatric (V1 Kermany)",
          "weights_path": w_path,
          "onnx_fp32_path": onnx_path,
          "thresholds_source": th_src,
          "missing_thresholds": miss_th,
          "t_low": cutoff,
          "t_high": cutoff,
          "operating_cutoff": cutoff,
          "band_empty": True,
          "supports_cohort_routing": False,
          "benchmark_metrics": row_metrics,
      }

  def list_models(self) -> Dict[str, Any]:
    """Returns metadata for all registered models."""
    items = []
    for mid, spec in self._registry.items():
      onnx_path = spec.get("onnx_fp32_path")
      onnx_avail = bool(ort is not None and onnx_path and os.path.exists(onnx_path))
      item = {
          "model_id": mid,
          "architecture": spec["architecture"],
          "display_name": spec["display_name"],
          "cohort_scope": spec["cohort_scope"],
          "is_default": mid == self.default_model_id,
          "weights_path": spec["weights_path"],
          "weights_available": os.path.exists(spec["weights_path"]),
          "onnx_fp32_path": onnx_path,
          "onnx_available": onnx_avail,
          "supported_runtimes": ["pytorch", "onnx"] if onnx_avail else ["pytorch"],
          "loaded_in_memory": mid in self._model_cache,
          "onnx_loaded_in_memory": mid in self._onnx_cache,
          "thresholds_source": spec["thresholds_source"],
          "operating_cutoff": spec["operating_cutoff"],
          "t_low": spec["t_low"],
          "t_high": spec["t_high"],
          "band_empty": spec["band_empty"],
          "supports_cohort_routing": spec["supports_cohort_routing"],
          "benchmark_metrics": spec["benchmark_metrics"],
      }
      if spec.get("cohort_thresholds"):
        item["cohort_thresholds"] = spec["cohort_thresholds"]
      if spec.get("calibration_temperatures"):
        item["calibration_temperatures"] = spec["calibration_temperatures"]
      items.append(item)
    return {"default_model_id": self.default_model_id, "count": len(items), "models": items}

  def _get_or_load_model(self, model_id: str) -> _CachedModelEntry:
    if model_id not in self._registry:
      raise ValueError(
          f"Unknown model_id '{model_id}'. Available models: {list(self._registry.keys())}"
      )
    if model_id not in self._model_cache:
      spec = self._registry[model_id]
      self._model_cache[model_id] = _CachedModelEntry(
          model_id=model_id,
          arch_name=spec["architecture"],
          weights_path=spec["weights_path"],
          device=self.device,
      )
    return self._model_cache[model_id]

  def _get_or_load_onnx_session(self, model_id: str):
    if ort is None:
      raise RuntimeError("onnxruntime is not installed in this environment.")
    spec = self._registry.get(model_id)
    if not spec:
      raise ValueError(f"Unknown model_id '{model_id}'.")
    onnx_path = spec.get("onnx_fp32_path")
    if not onnx_path or not os.path.exists(onnx_path):
      raise ValueError(
          f"ONNX FP32 runtime is not available for model_id '{model_id}'. Use runtime='pytorch'."
      )
    if model_id not in self._onnx_cache:
      opts = ort.SessionOptions()
      opts.intra_op_num_threads = 4
      opts.inter_op_num_threads = 1
      opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
      self._onnx_cache[model_id] = ort.InferenceSession(
          onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
      )
    return self._onnx_cache[model_id]

  def _resolve_temperature(self, model_id: str, cohort_used: str) -> float:
    if model_id != "densenet_unified" or not self._calibration_params:
      return 1.0
    temps = self._calibration_params.get("temperatures", {})
    if cohort_used == "adult" and "adult" in temps:
      return float(temps["adult"])
    if cohort_used == "pediatric" and "pediatric" in temps:
      return float(temps["pediatric"])
    if cohort_used == "unified_overall" and "overall" in temps:
      return float(temps["overall"])
    return 1.0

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
            "PneumoScan is currently operating on an **untrained ImageNet baseline**."
        )
      if self.missing_thresholds:
        st.warning(
            f"⚠️ **WARNING: Calibrated Thresholds Missing (`{self.thresholds_source}`)**"
        )
      elif self.t_low >= self.t_high or getattr(self, "band_empty", False):
        st.info(
            "ℹ️ **Dual-threshold band not needed:** Single operating cutoff "
            f"({self.t_high:.4f}) achieves target criteria (`band_empty: true`)."
        )
    except Exception:
      pass

  def _decode_dicom(self, file_bytes: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decodes DICOM pixel data (VOI LUT + MONOCHROME1 inversion) and extracts anonymized metadata."""
    ds = pydicom.dcmread(io.BytesIO(file_bytes), force=True)
    if not hasattr(ds, "PixelData"):
      raise ValueError("DICOM dataset does not contain PixelData.")

    raw_pixels = ds.pixel_array
    try:
      arr = apply_voi_lut(raw_pixels, ds).astype(np.float32)
    except Exception:
      arr = raw_pixels.astype(np.float32)

    if arr.ndim == 3:
      if arr.shape[-1] in (3, 4):
        arr = np.mean(arr[..., :3], axis=-1)
      else:
        arr = arr[0]

    arr_min = float(np.min(arr))
    arr_max = float(np.max(arr))
    if arr_max - arr_min > 1e-6:
      scaled = (arr - arr_min) / (arr_max - arr_min)
    else:
      scaled = np.zeros_like(arr, dtype=np.float32)

    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).strip().upper()
    if photometric == "MONOCHROME1":
      scaled = 1.0 - scaled

    raw_uint8 = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)

    # Extract strictly non-PHI anonymized metadata
    age_raw = str(getattr(ds, "PatientAge", "")).strip() or None
    age_years = parse_dicom_age_years(age_raw)
    sex_raw = str(getattr(ds, "PatientSex", "")).strip() or None
    view_pos = str(getattr(ds, "ViewPosition", "")).strip() or None
    modality = str(getattr(ds, "Modality", "")).strip() or None

    inferred_cohort = None
    if age_years is not None:
      inferred_cohort = "adult" if age_years >= 18.0 else "pediatric"

    anon_meta = {
        "patient_age_raw": age_raw,
        "patient_age_years": age_years,
        "patient_sex": sex_raw,
        "view_position": view_pos,
        "modality": modality,
        "photometric_interpretation": photometric,
        "inferred_cohort": inferred_cohort,
        "phi_stripped": True,
    }
    return raw_uint8, anon_meta

  def _normalize_uint8_to_tensor(self, img_224: np.ndarray) -> torch.Tensor:
    arr = np.stack([img_224] * 3, axis=-1).astype(np.float32) / 255.0
    arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return torch.from_numpy(arr).permute(2, 0, 1)

  def _preprocess_core(self, file_bytes: bytes, is_dicom: bool = False):
    crop_margin = float(self.cfg.get("dataset", {}).get("crop_margin", 0.05))
    clahe_clip = float(self.cfg.get("dataset", {}).get("clahe_clip", 2.0))
    img_size = int(self.cfg.get("dataset", {}).get("img_size", 224))

    dicom_meta = None
    if is_dicom:
      raw, dicom_meta = self._decode_dicom(file_bytes)
    else:
      nparr = np.frombuffer(file_bytes, np.uint8)
      raw = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
      if raw is None:
        pil_img = Image.open(io.BytesIO(file_bytes)).convert("L")
        raw = np.array(pil_img)

    h, w = raw.shape[:2]
    top = int(h * crop_margin)
    bottom = int(h * (1.0 - crop_margin))
    left = int(w * crop_margin)
    right = int(w * (1.0 - crop_margin))
    cropped = raw[top:bottom, left:right] if (bottom > top and right > left) else raw

    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    enhanced = clahe.apply(cropped)
    resized = cv2.resize(enhanced, (img_size, img_size))
    tensor = self._normalize_uint8_to_tensor(resized).unsqueeze(0).to(self.device)
    return raw, resized, tensor, dicom_meta

  def preprocess_image(self, file_bytes: bytes, is_dicom: bool = False):
    """Backwards-compatible V1 preprocess_image returning (raw, resized, tensor)."""
    raw, resized, tensor, _ = self._preprocess_core(file_bytes, is_dicom=is_dicom)
    return raw, resized, tensor

  def _build_tta_batch(self, resized_224: np.ndarray) -> Tuple[torch.Tensor, List[str]]:
    """Builds 5 deterministic TTA views from the 224x224 preprocessed radiograph:

    1. Original
    2. +3% center zoom-in (crop 1.5% border, resize back to 224x224)
    3. -3% zoom-out (shrink to 217x217 and reflect-pad back to 224x224)
    4. +5% contrast gain
    5. -5% contrast gain
    """
    h, w = resized_224.shape[:2]

    # +3% zoom in (keep inner 97%)
    margin = max(1, int(round(h * 0.015)))
    zoom_in = cv2.resize(
        resized_224[margin : h - margin, margin : w - margin],
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )

    # -3% zoom out (resize to ~97% and reflect-pad symmetrically to 224x224)
    small_sz = max(16, int(round(h * 0.97)))
    shrunk = cv2.resize(resized_224, (small_sz, small_sz), interpolation=cv2.INTER_AREA)
    pad_total = h - small_sz
    pad_top = pad_total // 2
    pad_bottom = pad_total - pad_top
    zoom_out = cv2.copyMakeBorder(
        shrunk, pad_top, pad_bottom, pad_top, pad_bottom, borderType=cv2.BORDER_REFLECT_101
    )

    # ±5% contrast gain centered at mid-gray 127.5
    f_img = resized_224.astype(np.float32)
    contrast_plus = np.clip(127.5 + 1.05 * (f_img - 127.5), 0, 255).astype(np.uint8)
    contrast_minus = np.clip(127.5 + 0.95 * (f_img - 127.5), 0, 255).astype(np.uint8)

    views = [resized_224, zoom_in, zoom_out, contrast_plus, contrast_minus]
    names = ["original", "scale_plus_3pct", "scale_minus_3pct", "contrast_plus_5pct", "contrast_minus_5pct"]
    batch = torch.stack([self._normalize_uint8_to_tensor(v) for v in views], dim=0).to(self.device)
    return batch, names

  def _resolve_thresholds(
      self,
      model_id: str,
      cohort: str,
      dicom_meta: Optional[Dict[str, Any]],
  ) -> Tuple[float, float, bool, str, str]:
    cohort_norm = (cohort or "auto").strip().lower()
    if cohort_norm not in ("auto", "adult", "pediatric"):
      raise ValueError(f"Invalid cohort '{cohort}'. Expected one of: 'auto', 'adult', 'pediatric'.")

    spec = self._registry[model_id]
    # Check if default model thresholds were manually overridden (e.g. Streamlit slider)
    if (
        model_id == self.default_model_id
        and cohort_norm == "auto"
        and (dicom_meta is None or dicom_meta.get("inferred_cohort") is None)
        and (abs(self.t_low - float(spec["t_low"])) > 1e-6 or abs(self.t_high - float(spec["t_high"])) > 1e-6)
    ):
      is_single = self.t_low >= self.t_high
      return float(self.t_low), float(self.t_high), is_single, "custom_override", "engine_instance_override"

    if spec.get("supports_cohort_routing") and spec.get("cohort_thresholds"):
      cohorts_map = spec["cohort_thresholds"]
      if cohort_norm in ("adult", "pediatric") and cohort_norm in cohorts_map:
        c = cohorts_map[cohort_norm]
        tl, th = float(c["t_low"]), float(c["t_high"])
        return tl, th, bool(c.get("band_empty", tl >= th)), cohort_norm, "explicit_parameter"

      # cohort_norm == "auto"
      if dicom_meta and dicom_meta.get("inferred_cohort") in cohorts_map:
        inferred = dicom_meta["inferred_cohort"]
        c = cohorts_map[inferred]
        tl, th = float(c["t_low"]), float(c["t_high"])
        age_raw = dicom_meta.get("patient_age_raw")
        age_yrs = dicom_meta.get("patient_age_years")
        return tl, th, bool(c.get("band_empty", tl >= th)), inferred, f"dicom_patient_age ({age_raw} -> {age_yrs}y)"

      tl, th = float(spec["t_low"]), float(spec["t_high"])
      return tl, th, bool(spec["band_empty"]), "unified_overall", "default_unified_unknown_age"

    # Single-cohort V1 model cutoffs
    tl, th = float(spec["t_low"]), float(spec["t_high"])
    is_single = bool(spec.get("band_empty", tl >= th))
    if cohort_norm in ("adult", "pediatric"):
      used = cohort_norm
      src = f"model_fixed_cutoff ({model_id}, requested={cohort_norm})"
    elif dicom_meta and dicom_meta.get("inferred_cohort"):
      used = dicom_meta["inferred_cohort"]
      src = f"model_fixed_cutoff ({model_id}, dicom_age={dicom_meta.get('patient_age_raw')})"
    else:
      used = "pediatric_v1"
      src = f"model_fixed_cutoff ({model_id})"
    return tl, th, is_single, used, src

  def _generate_cam_for_entry(
      self, entry: _CachedModelEntry, tensor: torch.Tensor, class_idx: int = 1
  ) -> np.ndarray:
    t = tensor.clone().detach().requires_grad_(True)
    entry.activations = None
    entry.gradients = None
    output = entry.model(t)
    score = output[0, class_idx]
    entry.model.zero_grad()
    score.backward()

    if entry.gradients is None or entry.activations is None:
      return np.zeros((224, 224), dtype=np.float32)

    grads = entry.gradients[0]
    acts = entry.activations[0]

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
      cam = np.zeros_like(cam, dtype=np.float32)
    return cam.astype(np.float32)

  def generate_cam_plus_plus(self, tensor: torch.Tensor, class_idx: int = 1, model_id: Optional[str] = None) -> np.ndarray:
    mid = model_id or self.default_model_id
    entry = self._get_or_load_model(mid)
    with entry.lock:
      return self._generate_cam_for_entry(entry, tensor, class_idx=class_idx)

  def _build_screening_note(
      self,
      model_id: str,
      cohort_used: str,
      tier: str,
      prob_mean: float,
      t_high: float,
      confidence_tier: str,
      uncertainty_std: float,
      zone_activations: Dict[str, float],
      dominant_zone: str,
      dicom_meta: Optional[Dict[str, Any]],
  ) -> str:
    sorted_zones = sorted(zone_activations.items(), key=lambda kv: kv[1], reverse=True)
    dom_pct = sorted_zones[0][1] * 100.0
    sec_zone, sec_share = sorted_zones[1][0], sorted_zones[1][1] * 100.0

    tier_label = {
        "ELEVATED_SCORE": "Elevated Pneumonia Probability",
        "BORDERLINE": "Borderline Indeterminate Probability",
        "LOW_SCORE": "Low Pneumonia Probability",
    }.get(tier, tier)

    view_info = ""
    if dicom_meta:
      parts = []
      if dicom_meta.get("view_position"):
        parts.append(f"View {dicom_meta['view_position']}")
      if dicom_meta.get("patient_age_raw"):
        parts.append(f"Age {dicom_meta['patient_age_raw']}")
      if dicom_meta.get("patient_sex"):
        parts.append(f"Sex {dicom_meta['patient_sex']}")
      if parts:
        view_info = f" [{' | '.join(parts)}]"

    if tier == "LOW_SCORE":
      zone_sentence = (
          f"Relative Grad-CAM++ baseline saliency concentrated in {dominant_zone} "
          f"({dom_pct:.1f}% share) and {sec_zone} ({sec_share:.1f}% share)."
      )
    else:
      zone_sentence = (
          f"Dominant Grad-CAM++ localization in {dominant_zone} lung zone "
          f"({dom_pct:.1f}% normalized activation share), followed by {sec_zone} ({sec_share:.1f}%)."
      )

    return (
        f"Preliminary AI Screening Summary ({model_id}, {cohort_used} cohort{view_info}): "
        f"{tier_label} — calibrated score {prob_mean:.4f} ({prob_mean * 100:.1f}%) vs. cutoff {t_high:.4f}. "
        f"Confidence: {confidence_tier} (TTA std={uncertainty_std:.4f}). "
        f"{zone_sentence} "
        f"{DISCLAIMER_CORE}"
    )

  def predict(
      self,
      file_bytes: bytes,
      is_dicom: bool = False,
      model_id: Optional[str] = None,
      cohort: str = "auto",
      enable_tta: bool = True,
      runtime: str = "pytorch",
  ) -> Dict[str, Any]:
    mid = model_id or self.default_model_id
    runtime_norm = (runtime or "pytorch").strip().lower()
    if runtime_norm in ("int8", "onnx_int8", "quint8"):
      raise ValueError(
          "Uncalibrated INT8 runtime is disabled for clinical safety due to probability drift "
          "verified in results/v3/onnx_benchmark.json. Use runtime='onnx' (FP32) or 'pytorch'."
      )
    if runtime_norm not in ("pytorch", "onnx"):
      raise ValueError(f"Unsupported runtime '{runtime}'. Expected 'pytorch' or 'onnx'.")

    entry = self._get_or_load_model(mid)
    spec = self._registry[mid]
    ort_session = self._get_or_load_onnx_session(mid) if runtime_norm == "onnx" else None

    _, resized_img, tensor, dicom_meta = self._preprocess_core(file_bytes, is_dicom=is_dicom)
    t_low, t_high, is_single_cutoff, cohort_used, cohort_source = self._resolve_thresholds(
        mid, cohort, dicom_meta
    )
    temperature = self._resolve_temperature(mid, cohort_used)
    cal_t_low = round(_map_threshold_for_temp(t_low, temperature), 6)
    cal_t_high = round(_map_threshold_for_temp(t_high, temperature), 6)

    with entry.lock:
      t0_infer = time.perf_counter()
      if enable_tta:
        tta_batch, tta_names = self._build_tta_batch(resized_img)
        if runtime_norm == "onnx" and ort_session is not None:
          in_name = ort_session.get_inputs()[0].name
          logits_np = ort_session.run(None, {in_name: tta_batch.cpu().numpy()})[0]
        else:
          with torch.no_grad():
            logits_np = entry.model(tta_batch).cpu().numpy()
      else:
        tta_names = ["original"]
        if runtime_norm == "onnx" and ort_session is not None:
          in_name = ort_session.get_inputs()[0].name
          logits_np = ort_session.run(None, {in_name: tensor.cpu().numpy()})[0]
        else:
          with torch.no_grad():
            logits_np = entry.model(tensor).cpu().numpy()
      inference_latency_ms = round((time.perf_counter() - t0_infer) * 1000.0, 2)

      raw_view_probs = [float(p) for p in _logits_to_pos_probs_np(logits_np, temperature=1.0)]
      cal_view_probs = [float(p) for p in _logits_to_pos_probs_np(logits_np, temperature=temperature)]

      raw_prob_mean = float(np.mean(raw_view_probs))
      prob_mean = float(np.mean(cal_view_probs))
      uncertainty_std = float(np.std(cal_view_probs)) if enable_tta else 0.0

      cam = self._generate_cam_for_entry(entry, tensor, class_idx=1)

    ci_low = max(0.0, prob_mean - 1.96 * uncertainty_std)
    ci_high = min(1.0, prob_mean + 1.96 * uncertainty_std)
    ci_95_approx = [round(ci_low, 4), round(ci_high, 4)]
    confidence_tier = classify_confidence_tier(prob_mean, uncertainty_std, cal_t_high)

    # Triage classification evaluated cleanly at calibrated equivalents (matching V2 boundaries)
    if is_single_cutoff:
      if prob_mean >= cal_t_high:
        tier = "ELEVATED_SCORE"
        badge = f"🔴 Elevated Score ({DISCLAIMER_CORE})"
        color = "#ef4444"
        recommendation = (
            "Model output indicates an elevated probability score above operating cutoff. "
            "Screening aid only; does not confirm clinical diagnosis or specific pathology. "
            "Requires radiologist review."
        )
      else:
        tier = "LOW_SCORE"
        badge = f"🟢 Low Score ({DISCLAIMER_CORE})"
        color = "#22c55e"
        recommendation = (
            "Model output falls below operating cutoff. Screening aid only; "
            "does not rule out pathology. Requires standard radiologist review and clinical correlation."
        )
    else:
      if prob_mean >= cal_t_high:
        tier = "ELEVATED_SCORE"
        badge = f"🔴 Elevated Score ({DISCLAIMER_CORE})"
        color = "#ef4444"
        recommendation = (
            "Model output indicates an elevated probability score above operating cutoff. "
            "Screening aid only; does not confirm clinical diagnosis or specific pathology. "
            "Requires radiologist review."
        )
      elif prob_mean < cal_t_low:
        tier = "LOW_SCORE"
        badge = f"🟢 Low Score ({DISCLAIMER_CORE})"
        color = "#22c55e"
        recommendation = (
            "Model output falls below lower rule-out cutoff. Screening aid only; "
            "does not rule out pathology. Requires standard radiologist review and clinical correlation."
        )
      else:
        tier = "BORDERLINE"
        badge = f"🟡 Borderline Score ({DISCLAIMER_CORE})"
        color = "#eab308"
        recommendation = (
            "Model output is in the indeterminate dual-threshold band. Screening aid only; "
            "priority radiologist review and clinical correlation required."
        )

    zone_activations = compute_lung_zone_activations(cam)
    dominant_zone = max(zone_activations.items(), key=lambda kv: kv[1])[0]

    screening_note = self._build_screening_note(
        model_id=mid,
        cohort_used=cohort_used,
        tier=tier,
        prob_mean=prob_mean,
        t_high=cal_t_high,
        confidence_tier=confidence_tier,
        uncertainty_std=uncertainty_std,
        zone_activations=zone_activations,
        dominant_zone=dominant_zone,
        dicom_meta=dicom_meta,
    )

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    base_rgb = cv2.cvtColor(resized_img, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(base_rgb, 0.65, heatmap, 0.35, 0)

    return {
        "scan_id": str(uuid.uuid4()),
        "model_id": mid,
        "model_name": spec["architecture"],
        "display_name": spec["display_name"],
        "runtime_used": "onnx_fp32" if runtime_norm == "onnx" else "pytorch_fp32",
        "inference_latency_ms": inference_latency_ms,
        "cohort_used": cohort_used,
        "cohort_routing_source": cohort_source,
        "tier": tier,
        "badge": badge,
        "color": color,
        "probability": prob_mean,
        "calibrated_probability": round(prob_mean, 4),
        "raw_probability": round(raw_prob_mean, 4),
        "temperature_applied": round(temperature, 6),
        "normal_probability": float(max(0.0, 1.0 - prob_mean)),
        "probability_mean": round(prob_mean, 4),
        "uncertainty_std": round(uncertainty_std, 4),
        "ci_95_approx": ci_95_approx,
        "confidence_tier": confidence_tier,
        "tta_enabled": bool(enable_tta),
        "tta_view_probabilities": {
            name: round(p, 4) for name, p in zip(tta_names, cal_view_probs)
        },
        "t_low": t_low,
        "t_high": t_high,
        "calibrated_t_low": round(cal_t_low, 4),
        "calibrated_t_high": round(cal_t_high, 4),
        "is_single_cutoff": is_single_cutoff,
        "band_empty": is_single_cutoff,
        "operating_band_display": (
            f"Single Cutoff: {cal_t_high:.4f} (V2 raw {t_high:.4f})"
            if is_single_cutoff
            else f"Calibrated Band: T_low={cal_t_low:.4f}, T_high={cal_t_high:.4f}"
        ),
        "zone_activations": zone_activations,
        "dominant_zone": dominant_zone,
        "screening_note": screening_note,
        "dicom_metadata": dicom_meta,
        "recommendation": recommendation,
        "original_image": base_rgb,
        "overlay_image": overlay,
        "heatmap": heatmap,
        "weights_source": spec.get("onnx_fp32_path") if runtime_norm == "onnx" else entry.weights_source,
        "thresholds_source": spec["thresholds_source"],
    }
