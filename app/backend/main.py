import base64
from datetime import datetime
import io
import json
import os
from pathlib import Path
import sys
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
import pandas as pd
from PIL import Image

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from app.engine import PneumoScanEngine

app = FastAPI(
    title="PneumoScan AI API",
    description="Diagnostic assistance API for pediatric chest X-ray screening. Model output, requires radiologist review.",
    version="1.0.0",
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

# Global engine instance initialized on startup
engine: PneumoScanEngine = None


def get_engine() -> PneumoScanEngine:
  global engine
  if engine is None:
    # Use CPU by default for robust production serving
    engine = PneumoScanEngine(config_path="configs/densenet121.yaml", device="cpu")
  return engine


def numpy_to_base64_png(arr: np.ndarray) -> str:
  """Converts an RGB or Grayscale numpy array to a base64 encoded PNG string."""
  pil_img = Image.fromarray(arr.astype(np.uint8))
  buf = io.BytesIO()
  pil_img.save(buf, format="PNG")
  return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.get("/health")
def health_check():
  eng = get_engine()
  return {
      "status": "healthy",
      "model_loaded": eng.cfg.get("model", {}).get("name", "densenet121"),
      "weights_source": eng.weights_source,
      "thresholds_source": eng.thresholds_source,
      "operating_threshold": eng.t_high,
      "band_empty": eng.band_empty,
      "device": str(eng.device),
      "timestamp": datetime.now().isoformat(),
  }


def _load_json_if_exists(path: str):
  if os.path.exists(path):
    with open(path, "r") as f:
      return json.load(f)
  return None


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
  """Serves verified JSON and CSV metrics artifacts strictly from results/."""
  results = {}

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
async def predict_image(file: UploadFile = File(...)):
  """Uploads a chest X-ray image (JPEG/PNG, DICOM experimental, <15MB)

  and returns model prediction, probability, operating cutoff,
  and base64 Grad-CAM++ saliency overlays.
  """
  # 1. Validate file extension / format
  filename = file.filename.lower() if file.filename else ""
  valid_exts = [".jpg", ".jpeg", ".png", ".dcm", ".dicom"]
  is_dicom = filename.endswith(".dcm") or filename.endswith(".dicom")
  has_valid_ext = any(filename.endswith(ext) for ext in valid_exts)

  if not has_valid_ext and not (file.content_type and any(t in file.content_type for t in ["image/jpeg", "image/png", "dicom"])):
    raise HTTPException(
        status_code=400,
        detail="Unsupported file format. Please upload a JPEG or PNG chest X-ray image (DICOM experimental).",
    )

  # 2. In-memory read with 15MB limit check
  content = await file.read()
  if len(content) == 0:
    raise HTTPException(status_code=400, detail="Uploaded file is empty.")

  max_bytes = 15 * 1024 * 1024  # 15 MB
  if len(content) > max_bytes:
    raise HTTPException(
        status_code=413,
        detail=f"Payload too large. Upload size ({len(content)/(1024*1024):.1f}MB) exceeds the 15MB limit.",
    )

  # 3. Forward pass through engine
  eng = get_engine()
  try:
    pred_res = eng.predict(content, is_dicom=is_dicom)
  except Exception as e:
    raise HTTPException(
        status_code=422,
        detail=f"Failed to decode and process medical image: {str(e)}",
    )

  # 4. Convert images to base64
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
      "disclaimer": "Model output, requires radiologist review. Screening aid only; does not provide definitive medical diagnosis.",
      "original_image_base64": orig_b64,
      "overlay_image_base64": overlay_b64,
      "heatmap_base64": heatmap_b64,
  }


if __name__ == "__main__":
  import uvicorn
  uvicorn.run("app.backend.main:app", host="0.0.0.0", port=8000, reload=True)
