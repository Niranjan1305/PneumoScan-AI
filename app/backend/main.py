import base64
from datetime import datetime
import io
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import numpy as np
import pandas as pd
from PIL import Image
from pydantic import BaseModel

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from app.backend.audit_db import get_feedback_summary, init_audit_db, insert_feedback_entry
from app.backend.engine import DISCLAIMER_CORE, FULL_DISCLAIMER, PneumoScanEngine

app = FastAPI(
    title="PneumoScan AI API",
    description=f"Dual-cohort clinical screening assistance API for pediatric and adult chest X-rays. {DISCLAIMER_CORE}.",
    version="3.0.0",
)

# Enable CORS for local React/Vite development frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB per file
MAX_BATCH_FILES = 20
VALID_EXTS = (".jpg", ".jpeg", ".png", ".dcm", ".dicom")

# Global engine instance initialized on demand
engine: Optional[PneumoScanEngine] = None


def get_engine() -> PneumoScanEngine:
  global engine
  if engine is None:
    engine = PneumoScanEngine(
        config_path="configs/v2_densenet_unified.yaml",
        device="cpu",
        default_model_id="densenet_unified",
    )
  return engine


def numpy_to_base64_png(arr: np.ndarray) -> str:
  """Converts an RGB or Grayscale numpy array to a base64 encoded PNG string."""
  pil_img = Image.fromarray(arr.astype(np.uint8))
  buf = io.BytesIO()
  pil_img.save(buf, format="PNG")
  return base64.b64encode(buf.getvalue()).decode("utf-8")


def _load_json_if_exists(path: str):
  if os.path.exists(path):
    with open(path, "r", encoding="utf-8") as f:
      return json.load(f)
  return None


def _parse_bool_flag(val: Any, default: bool = True) -> bool:
  if val is None:
    return default
  if isinstance(val, bool):
    return val
  s = str(val).strip().lower()
  if s in ("true", "1", "yes", "y", "on"):
    return True
  if s in ("false", "0", "no", "n", "off"):
    return False
  return default


async def _resolve_predict_params(
    request: Request,
    eng: PneumoScanEngine,
    model_id: Optional[str],
    cohort: Optional[str],
    enable_tta: Optional[bool],
    runtime: Optional[str] = None,
) -> Tuple[str, str, bool, str]:
  form_data = await request.form()
  resolved_model_id = model_id or form_data.get("model_id") or eng.default_model_id
  resolved_cohort = cohort or form_data.get("cohort") or "auto"
  resolved_runtime = str(runtime or form_data.get("runtime") or "pytorch").strip().lower()
  if enable_tta is not None:
    resolved_tta = bool(enable_tta)
  else:
    resolved_tta = _parse_bool_flag(form_data.get("enable_tta"), default=True)

  available_models = list(eng._registry.keys())
  if resolved_model_id not in available_models:
    raise HTTPException(
        status_code=400,
        detail=f"Unknown model_id '{resolved_model_id}'. Available models: {available_models}",
    )
  if str(resolved_cohort).strip().lower() not in ("auto", "adult", "pediatric"):
    raise HTTPException(
        status_code=400,
        detail=f"Invalid cohort '{resolved_cohort}'. Must be 'auto', 'adult', or 'pediatric'.",
    )
  if resolved_runtime in ("int8", "onnx_int8", "quint8"):
    raise HTTPException(
        status_code=400,
        detail=(
            "Uncalibrated INT8 runtime is disabled for clinical safety due to probability drift "
            "verified in results/v3/onnx_benchmark.json. Use runtime='onnx' (FP32) or 'pytorch'."
        ),
    )
  if resolved_runtime not in ("pytorch", "onnx"):
    raise HTTPException(
        status_code=400,
        detail=f"Invalid runtime '{resolved_runtime}'. Must be 'pytorch' or 'onnx'.",
    )
  if resolved_runtime == "onnx":
    onnx_path = eng._registry[str(resolved_model_id)].get("onnx_fp32_path")
    if not onnx_path or not os.path.exists(onnx_path):
      raise HTTPException(
          status_code=400,
          detail=f"ONNX FP32 runtime is not exported for model_id '{resolved_model_id}'. Use 'pytorch'.",
      )
  return str(resolved_model_id), str(resolved_cohort).strip().lower(), resolved_tta, resolved_runtime


def _validate_upload_metadata(upload: UploadFile) -> bool:
  filename = (upload.filename or "").lower()
  is_dicom = filename.endswith(".dcm") or filename.endswith(".dicom")
  has_valid_ext = any(filename.endswith(ext) for ext in VALID_EXTS)
  ct = (upload.content_type or "").lower()
  has_valid_ct = any(t in ct for t in ("image/jpeg", "image/png", "dicom"))
  if "dicom" in ct:
    is_dicom = True

  if not has_valid_ext and not has_valid_ct:
    raise HTTPException(
        status_code=400,
        detail="Unsupported file format. Please upload a JPEG, PNG, or DICOM (.dcm) chest X-ray image.",
    )
  return is_dicom


async def _read_validated_upload(upload: UploadFile) -> Tuple[bytes, bool]:
  is_dicom = _validate_upload_metadata(upload)
  content = await upload.read()
  if len(content) == 0:
    raise HTTPException(status_code=400, detail="Uploaded file is empty.")
  if len(content) > MAX_UPLOAD_BYTES:
    raise HTTPException(
        status_code=413,
        detail=f"Payload too large. Upload size ({len(content) / (1024 * 1024):.1f}MB) exceeds the 15MB limit.",
    )
  if not is_dicom and len(content) > 132 and content[128:132] == b"DICM":
    is_dicom = True
  return content, is_dicom


def _format_prediction_payload(pred_res: Dict[str, Any]) -> Dict[str, Any]:
  orig_b64 = numpy_to_base64_png(pred_res["original_image"])
  overlay_b64 = numpy_to_base64_png(pred_res["overlay_image"])
  heatmap_b64 = numpy_to_base64_png(pred_res["heatmap"])

  predicted_label = "PNEUMONIA" if pred_res["tier"] == "ELEVATED_SCORE" else "NORMAL"

  return {
      "probability": round(pred_res["probability"], 4),
      "normal_probability": round(pred_res["normal_probability"], 4),
      "predicted_label": predicted_label,
      "tier": pred_res["tier"],
      "badge": pred_res["badge"],
      "color": pred_res["color"],
      "operating_threshold": pred_res["t_high"],
      "t_low": pred_res["t_low"],
      "t_high": pred_res["t_high"],
      "is_single_cutoff": pred_res["is_single_cutoff"],
      "operating_band_display": pred_res["operating_band_display"],
      "recommendation": pred_res["recommendation"],
      "disclaimer": FULL_DISCLAIMER,
      "original_image_base64": orig_b64,
      "overlay_image_base64": overlay_b64,
      "heatmap_base64": heatmap_b64,
      # V2 & V3 clinical intelligence, calibration, ONNX runtime & cohort routing fields
      "scan_id": pred_res["scan_id"],
      "model_id": pred_res["model_id"],
      "model_name": pred_res["model_name"],
      "display_name": pred_res["display_name"],
      "runtime_used": pred_res["runtime_used"],
      "inference_latency_ms": pred_res["inference_latency_ms"],
      "calibrated_probability": pred_res["calibrated_probability"],
      "raw_probability": pred_res["raw_probability"],
      "temperature_applied": pred_res["temperature_applied"],
      "calibrated_t_low": pred_res["calibrated_t_low"],
      "calibrated_t_high": pred_res["calibrated_t_high"],
      "calibrated_operating_threshold": pred_res["calibrated_t_high"],
      "cohort_used": pred_res["cohort_used"],
      "cohort_routing_source": pred_res["cohort_routing_source"],
      "probability_mean": pred_res["probability_mean"],
      "uncertainty_std": pred_res["uncertainty_std"],
      "ci_95_approx": pred_res["ci_95_approx"],
      "confidence_tier": pred_res["confidence_tier"],
      "tta_enabled": pred_res["tta_enabled"],
      "tta_view_probabilities": pred_res["tta_view_probabilities"],
      "zone_activations": pred_res["zone_activations"],
      "dominant_zone": pred_res["dominant_zone"],
      "screening_note": pred_res["screening_note"],
      "dicom_metadata": pred_res["dicom_metadata"],
      "weights_source": pred_res["weights_source"],
      "thresholds_source": pred_res["thresholds_source"],
  }


@app.get("/health")
def health_check():
  eng = get_engine()
  return {
      "status": "healthy",
      "model_loaded": eng.default_model_id,
      "default_model_id": eng.default_model_id,
      "registered_models": list(eng._registry.keys()),
      "weights_source": eng.weights_source,
      "thresholds_source": eng.thresholds_source,
      "operating_threshold": eng.t_high,
      "band_empty": eng.band_empty,
      "device": str(eng.device),
      "timestamp": datetime.now().isoformat(),
  }


@app.get("/models")
def list_registered_models():
  """Returns the multi-model registry with threshold sources and verified benchmark metrics."""
  eng = get_engine()
  return eng.list_models()


def _compute_subtype_breakdown(cutoff: float):
  """Computes exact subtype recall/specificity (read-only) from results/test_predictions.csv."""
  preds_path = "results/test_predictions.csv"
  if not os.path.exists(preds_path):
    return None

  df = pd.read_csv(preds_path)
  if "subtype" not in df.columns or "predicted_label" not in df.columns:
    return None

  breakdown = {
      "operating_threshold": float(cutoff),
      "total_samples": int(len(df)),
  }
  for subtype in ["BACTERIA", "VIRUS", "NORMAL"]:
    sub = df[df["subtype"] == subtype]
    total = int(len(sub))
    if total == 0:
      continue
    if subtype == "NORMAL":
      correct = int((sub["predicted_label"] == 0).sum())
      metric_key = "specificity"
    else:
      correct = int((sub["predicted_label"] == 1).sum())
      metric_key = "recall"
    ratio = float(correct / total)
    breakdown[subtype] = {
        "correct": correct,
        "total": total,
        metric_key: round(ratio, 4),
        f"{metric_key}_pct": round(ratio * 100.0, 2),
    }
  return breakdown


@app.get("/metrics")
def get_metrics():
  """Serves verified JSON and CSV metrics artifacts strictly from results/ and results/v2/."""
  results: Dict[str, Any] = {}

  test_metrics = _load_json_if_exists("results/test_metrics.json")
  if test_metrics is not None:
    results["test_metrics"] = test_metrics

  confusion_matrix = _load_json_if_exists("results/confusion_matrix.json")
  if confusion_matrix is not None:
    results["confusion_matrix"] = confusion_matrix

  thresholds = _load_json_if_exists("results/thresholds.json")
  if thresholds is not None:
    results["thresholds"] = thresholds

  shortcut_stats = _load_json_if_exists("results/shortcut_stats_baseline.json")
  if shortcut_stats is not None:
    results["shortcut_stats_baseline"] = shortcut_stats

  shortcut_audit = _load_json_if_exists("results/shortcut_audit.json")
  if shortcut_audit is not None:
    results["shortcut_audit"] = shortcut_audit

  ablation_summary = _load_json_if_exists("results/ablations/ablation_summary.json")
  if ablation_summary is not None:
    results["ablation_summary"] = ablation_summary

  cutoff = None
  if thresholds is not None and "t_high" in thresholds:
    cutoff = float(thresholds["t_high"])
  elif test_metrics is not None and "operating_threshold" in test_metrics:
    cutoff = float(test_metrics["operating_threshold"])

  if cutoff is not None:
    subtype_breakdown = _compute_subtype_breakdown(cutoff)
    if subtype_breakdown is not None:
      results["subtype_breakdown"] = subtype_breakdown

  if os.path.exists("results/comparison.csv"):
    df = pd.read_csv("results/comparison.csv")
    results["comparison"] = df.to_dict(orient="records")
  else:
    results["comparison"] = []

  # Append V2 metrics dynamically from results/v2/*.json
  v2_domain_shift = _load_json_if_exists("results/v2/domain_shift_summary.json")
  if v2_domain_shift is not None:
    results["v2_domain_shift"] = v2_domain_shift

  v2_gradcam_localization = _load_json_if_exists("results/v2/gradcam_localization_metrics.json")
  if v2_gradcam_localization is not None:
    results["v2_gradcam_localization"] = v2_gradcam_localization

  v2_unified_thresholds = _load_json_if_exists("results/v2/unified_thresholds.json")
  if v2_unified_thresholds is not None:
    results["v2_unified_thresholds"] = v2_unified_thresholds

  # Append V3 calibration, fairness, ONNX runtime, and external NIH confounder artifacts
  v3_cal = _load_json_if_exists("results/v3/calibration_and_fairness.json")
  if v3_cal is not None:
    results["v3_calibration_fairness"] = v3_cal

  v3_onnx = _load_json_if_exists("results/v3/onnx_benchmark.json")
  if v3_onnx is not None:
    results["v3_onnx_benchmark"] = v3_onnx

  v3_nih = _load_json_if_exists("results/v3/nih_confounder_audit.json")
  if v3_nih is not None:
    results["v3_nih_confounders"] = v3_nih

  return results


@app.get("/demo-samples")
def list_demo_samples():
  """Returns manifest of available demo chest X-ray samples."""
  manifest_path = "demo_samples/manifest.csv"
  if not os.path.exists(manifest_path):
    raise HTTPException(status_code=404, detail="Demo samples manifest not found.")

  df = pd.read_csv(manifest_path)
  samples = []
  for _, row in df.iterrows():
    fn = row["demo_filename"]
    f_path = os.path.join("demo_samples", fn)
    if os.path.exists(f_path):
      samples.append({
          "demo_filename": fn,
          "ground_truth_class": row["ground_truth_class"],
          "subtype": row.get("subtype", "UNKNOWN"),
          "patient_id": str(row["patient_id"]),
          "file_size": os.path.getsize(f_path),
      })
  return {"count": len(samples), "samples": samples}


@app.get("/demo-samples/{filename}")
def get_demo_sample_file(filename: str):
  """Serves the actual demo sample image."""
  safe_filename = os.path.basename(filename)
  f_path = os.path.join("demo_samples", safe_filename)
  if not os.path.exists(f_path):
    raise HTTPException(status_code=404, detail=f"Demo sample {safe_filename} not found.")
  return FileResponse(f_path, media_type="image/jpeg")


@app.post("/predict")
async def predict_image(
    request: Request,
    file: UploadFile = File(...),
    model_id: Optional[str] = Query(default=None),
    cohort: Optional[str] = Query(default=None),
    enable_tta: Optional[bool] = Query(default=None),
    runtime: Optional[str] = Query(default=None),
):
  """Uploads a chest X-ray image (JPEG/PNG/DICOM, <15MB) and returns calibrated probability,

  5-pass TTA epistemic uncertainty, cohort-routed thresholds, 6-zone Grad-CAM++ localization,
  and a structured screening note. Supports runtime='pytorch' or 'onnx' (FP32).
  """
  content, is_dicom = await _read_validated_upload(file)
  eng = get_engine()
  resolved_model_id, resolved_cohort, resolved_tta, resolved_runtime = await _resolve_predict_params(
      request, eng, model_id, cohort, enable_tta, runtime
  )

  try:
    pred_res = eng.predict(
        content,
        is_dicom=is_dicom,
        model_id=resolved_model_id,
        cohort=resolved_cohort,
        enable_tta=resolved_tta,
        runtime=resolved_runtime,
    )
  except Exception as e:
    raise HTTPException(
        status_code=422,
        detail=f"Failed to decode and process medical image: {str(e)}",
    )

  return _format_prediction_payload(pred_res)


def _classify_triage_priority(payload: Dict[str, Any]) -> Tuple[int, str]:
  """Maps prediction payload to (priority_bucket, triage_category):

  0 = PNEUMONIA (high-risk elevated score)
  1 = UNCERTAIN (indeterminate band or high TTA epistemic uncertainty / near cutoff)
  2 = NORMAL (confident low score)
  """
  if payload["predicted_label"] == "PNEUMONIA":
    return 0, "PNEUMONIA"
  if payload["tier"] == "BORDERLINE" or "Uncertain" in payload["confidence_tier"]:
    return 1, "UNCERTAIN"
  return 2, "NORMAL"


@app.post("/predict-batch")
async def predict_batch(
    request: Request,
    files: List[UploadFile] = File(...),
    model_id: Optional[str] = Query(default=None),
    cohort: Optional[str] = Query(default=None),
    enable_tta: Optional[bool] = Query(default=None),
    runtime: Optional[str] = Query(default=None),
):
  """Batch triage endpoint for up to 20 images/DICOMs, returning a priority-sorted worklist."""
  if not files:
    raise HTTPException(status_code=400, detail="No files provided for batch triage.")
  if len(files) > MAX_BATCH_FILES:
    raise HTTPException(
        status_code=400,
        detail=f"Batch size {len(files)} exceeds maximum limit of {MAX_BATCH_FILES} scans.",
    )

  eng = get_engine()
  resolved_model_id, resolved_cohort, resolved_tta, resolved_runtime = await _resolve_predict_params(
      request, eng, model_id, cohort, enable_tta, runtime
  )

  scored_items: List[Dict[str, Any]] = []
  for upload in files:
    content, is_dicom = await _read_validated_upload(upload)
    try:
      pred_res = eng.predict(
          content,
          is_dicom=is_dicom,
          model_id=resolved_model_id,
          cohort=resolved_cohort,
          enable_tta=resolved_tta,
          runtime=resolved_runtime,
      )
    except Exception as e:
      raise HTTPException(
          status_code=422,
          detail=f"Failed to process '{upload.filename}': {str(e)}",
      )
    payload = _format_prediction_payload(pred_res)
    bucket, category = _classify_triage_priority(payload)
    payload["filename"] = upload.filename or "unnamed_scan"
    payload["priority_bucket"] = bucket
    payload["triage_category"] = category
    scored_items.append(payload)

  # Priority sort: PNEUMONIA (0) first, UNCERTAIN (1) second, NORMAL (2) last; highest risk first within each bucket
  scored_items.sort(
      key=lambda item: (item["priority_bucket"], -item["probability"], -item["uncertainty_std"])
  )
  for rank_idx, item in enumerate(scored_items, start=1):
    item["worklist_rank"] = rank_idx

  pneumonia_count = sum(1 for x in scored_items if x["triage_category"] == "PNEUMONIA")
  uncertain_count = sum(1 for x in scored_items if x["triage_category"] == "UNCERTAIN")
  normal_count = sum(1 for x in scored_items if x["triage_category"] == "NORMAL")

  return {
      "model_id": resolved_model_id,
      "cohort_requested": resolved_cohort,
      "tta_enabled": resolved_tta,
      "runtime_requested": resolved_runtime,
      "count": len(scored_items),
      "summary": {
          "pneumonia_count": pneumonia_count,
          "uncertain_count": uncertain_count,
          "normal_count": normal_count,
      },
      "disclaimer": FULL_DISCLAIMER,
      "results": scored_items,
  }


class FeedbackSubmission(BaseModel):
  scan_id: Optional[str] = None
  filename: str
  model_id: str
  cohort: str
  predicted_label: str
  probability: float
  confidence_tier: Optional[str] = None
  dominant_zone: Optional[str] = None
  clinician_verdict: Literal[
      "confirmed_ai",
      "false_positive",
      "false_negative",
      "uncertain_escalated",
  ]
  corrected_label: str
  radiologist_notes: Optional[str] = ""


@app.post("/feedback")
def submit_clinician_feedback(payload: FeedbackSubmission):
  """Persists radiologist confirmation/override telemetry into data/clinical_audit.db."""
  init_audit_db()
  record = insert_feedback_entry(payload.model_dump())
  summary = get_feedback_summary(limit=20)
  return {
      "status": "recorded",
      "record": record,
      "summary": summary,
      "disclaimer": FULL_DISCLAIMER,
  }


@app.get("/feedback/summary")
def read_feedback_summary(limit: int = Query(default=20, ge=1, le=200)):
  """Returns cumulative clinician-in-the-loop agreement telemetry and recent audit log entries."""
  init_audit_db()
  summary = get_feedback_summary(limit=limit)
  summary["disclaimer"] = FULL_DISCLAIMER
  return summary


if __name__ == "__main__":
  import uvicorn
  uvicorn.run("app.backend.main:app", host="0.0.0.0", port=8000, reload=True)
