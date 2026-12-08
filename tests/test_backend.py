import datetime
import io
import json
import os
import sys

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage
import pytest
from PIL import Image

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.backend.main import app

client = TestClient(app)


# ----------------- V1 BACKWARDS-COMPATIBLE TESTS (7 EXISTING) -----------------

def test_health_endpoint():
  response = client.get("/health")
  assert response.status_code == 200
  data = response.json()
  assert data["status"] == "healthy"
  assert "model_loaded" in data
  assert "operating_threshold" in data
  assert "device" in data


def test_metrics_endpoint():
  response = client.get("/metrics")
  assert response.status_code == 200
  data = response.json()
  # Verify keys exist
  assert "test_metrics" in data or "confusion_matrix" in data


def test_demo_samples_endpoint():
  response = client.get("/demo-samples")
  assert response.status_code == 200
  data = response.json()
  assert "count" in data
  assert "samples" in data
  assert data["count"] > 0
  sample_fn = data["samples"][0]["demo_filename"]

  # Check demo sample file retrieval
  file_resp = client.get(f"/demo-samples/{sample_fn}")
  assert file_resp.status_code == 200
  assert file_resp.headers["content-type"] in ["image/jpeg", "image/png"]


def test_predict_valid_image():
  # Create a synthetic 224x224 grayscale image
  img = Image.fromarray(np.random.randint(0, 255, (224, 224), dtype=np.uint8))
  buf = io.BytesIO()
  img.save(buf, format="JPEG")
  buf.seek(0)

  response = client.post(
      "/predict",
      files={"file": ("test_xray.jpg", buf, "image/jpeg")},
  )
  assert response.status_code == 200
  data = response.json()

  # Check response schema
  assert "probability" in data
  assert 0.0 <= data["probability"] <= 1.0
  assert "predicted_label" in data
  assert data["predicted_label"] in ["PNEUMONIA", "NORMAL"]
  assert "tier" in data
  assert "operating_threshold" in data
  assert "disclaimer" in data
  assert "requires radiologist review" in data["disclaimer"]
  assert "original_image_base64" in data
  assert "overlay_image_base64" in data
  assert len(data["original_image_base64"]) > 100
  assert len(data["overlay_image_base64"]) > 100


def test_predict_invalid_file_format():
  # Text file upload attempt
  buf = io.BytesIO(b"Hello world, this is not an image.")
  response = client.post(
      "/predict",
      files={"file": ("malicious.txt", buf, "text/plain")},
  )
  assert response.status_code == 400
  assert "Unsupported file format" in response.json()["detail"]


def test_predict_empty_file():
  buf = io.BytesIO(b"")
  response = client.post(
      "/predict",
      files={"file": ("empty.jpg", buf, "image/jpeg")},
  )
  assert response.status_code == 400
  assert "empty" in response.json()["detail"].lower()


def test_predict_oversized_file():
  # Create payload larger than 15MB (e.g. 16 MB)
  oversized_bytes = b"0" * (16 * 1024 * 1024)
  buf = io.BytesIO(oversized_bytes)
  response = client.post(
      "/predict",
      files={"file": ("large_scan.png", buf, "image/png")},
  )
  assert response.status_code == 413
  assert "Payload too large" in response.json()["detail"]


# ----------------- V2 EXPANDED CLINICAL SUITE TESTS -----------------

def _build_synthetic_dicom_bytes(
    photometric: str = "MONOCHROME1",
    patient_age: str = "045Y",
    patient_sex: str = "F",
    view_position: str = "AP",
) -> bytes:
  """Creates an in-memory secondary capture chest DICOM with PHI tags to test stripping."""
  file_meta = FileMetaDataset()
  file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
  file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
  file_meta.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID
  file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

  ds = FileDataset("synthetic.dcm", {}, file_meta=file_meta, preamble=b"\0" * 128)
  ds.SOPClassUID = SecondaryCaptureImageStorage
  ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
  ds.Modality = "DX"
  ds.PatientName = "DOE^SECRET_PATIENT"
  ds.PatientID = "PHI_ID_987654"
  ds.PatientBirthDate = "19800101"
  ds.PatientAge = patient_age
  ds.PatientSex = patient_sex
  ds.ViewPosition = view_position
  ds.StudyDate = datetime.datetime.now().strftime("%Y%m%d")

  arr = np.linspace(100, 3500, 128 * 128, dtype=np.uint16).reshape((128, 128))
  ds.Rows, ds.Columns = arr.shape
  ds.PhotometricInterpretation = photometric
  ds.SamplesPerPixel = 1
  ds.BitsAllocated = 16
  ds.BitsStored = 12
  ds.HighBit = 11
  ds.PixelRepresentation = 0
  ds.PixelData = arr.tobytes()

  out = io.BytesIO()
  pydicom.dcmwrite(out, ds, enforce_file_format=True)
  return out.getvalue()


def test_models_registry_endpoint():
  response = client.get("/models")
  assert response.status_code == 200
  data = response.json()
  assert data["default_model_id"] == "densenet_unified"
  model_ids = {m["model_id"]: m for m in data["models"]}
  for expected_id in ["densenet_unified", "densenet121", "efficientnet_b0", "resnet50", "custom_cnn"]:
    assert expected_id in model_ids
    assert model_ids[expected_id]["weights_available"] is True

  comp_df = pd.read_csv("results/comparison.csv")
  eff_cutoff = float(comp_df.loc[comp_df["Model"] == "EfficientNet-B0", "Operating_Cutoff"].iloc[0])
  assert model_ids["efficientnet_b0"]["operating_cutoff"] == pytest.approx(eff_cutoff, abs=1e-4)


def test_metrics_endpoint_includes_v2_artifacts():
  response = client.get("/metrics")
  assert response.status_code == 200
  data = response.json()
  assert "v2_domain_shift" in data
  assert "v2_gradcam_localization" in data
  assert "v2_unified_thresholds" in data

  with open("results/v2/unified_thresholds.json", "r", encoding="utf-8") as f:
    expected_th = json.load(f)
  assert data["v2_unified_thresholds"]["t_high"] == expected_th["t_high"]


def test_predict_efficientnet_tta_and_six_lung_zones():
  img = Image.fromarray(np.random.randint(20, 220, (256, 256), dtype=np.uint8))
  buf = io.BytesIO()
  img.save(buf, format="PNG")
  buf.seek(0)

  response = client.post(
      "/predict?model_id=efficientnet_b0&enable_tta=true",
      files={"file": ("effnet_test.png", buf, "image/png")},
  )
  assert response.status_code == 200
  data = response.json()

  assert data["model_id"] == "efficientnet_b0"
  assert data["tta_enabled"] is True
  assert len(data["tta_view_probabilities"]) == 5
  assert "probability_mean" in data
  assert "uncertainty_std" in data
  assert isinstance(data["ci_95_approx"], list) and len(data["ci_95_approx"]) == 2
  assert 0.0 <= data["ci_95_approx"][0] <= data["ci_95_approx"][1] <= 1.0
  assert data["confidence_tier"] in [
      "High Confidence",
      "Moderate Confidence",
      "Uncertain — Priority Radiologist Review",
  ]

  expected_zones = {
      "Right Upper",
      "Right Mid",
      "Right Lower",
      "Left Upper",
      "Left Mid",
      "Left Lower",
  }
  zones = data["zone_activations"]
  assert set(zones.keys()) == expected_zones
  assert sum(zones.values()) == pytest.approx(1.0, abs=0.02)
  assert data["dominant_zone"] in expected_zones
  assert data["dominant_zone"] in data["screening_note"]
  assert data["screening_note"].endswith("Model output, requires radiologist review")


def test_predict_dicom_monochrome1_auto_cohort_and_phi_strip():
  with open("results/v2/unified_thresholds.json", "r", encoding="utf-8") as f:
    unified_th = json.load(f)

  # Adult DICOM (045Y, MONOCHROME1) -> auto-routes to adult thresholds
  adult_dcm = _build_synthetic_dicom_bytes(photometric="MONOCHROME1", patient_age="045Y")
  resp_adult = client.post(
      "/predict",
      files={"file": ("adult_scan.dcm", io.BytesIO(adult_dcm), "application/dicom")},
  )
  assert resp_adult.status_code == 200
  adult_data = resp_adult.json()

  assert adult_data["model_id"] == "densenet_unified"
  assert adult_data["cohort_used"] == "adult"
  assert adult_data["t_low"] == pytest.approx(unified_th["cohorts"]["adult"]["t_low"], abs=1e-4)
  assert adult_data["t_high"] == pytest.approx(unified_th["cohorts"]["adult"]["t_high"], abs=1e-4)
  assert adult_data["dicom_metadata"]["patient_age_raw"] == "045Y"
  assert adult_data["dicom_metadata"]["patient_age_years"] == 45.0
  assert adult_data["dicom_metadata"]["photometric_interpretation"] == "MONOCHROME1"
  assert adult_data["dicom_metadata"]["phi_stripped"] is True

  raw_text = json.dumps(adult_data)
  assert "DOE^SECRET_PATIENT" not in raw_text
  assert "PHI_ID_987654" not in raw_text
  assert "19800101" not in raw_text

  # Pediatric DICOM (018M -> 1.5y) -> auto-routes to pediatric thresholds
  ped_dcm = _build_synthetic_dicom_bytes(photometric="MONOCHROME2", patient_age="018M")
  resp_ped = client.post(
      "/predict",
      files={"file": ("ped_scan.dcm", io.BytesIO(ped_dcm), "application/dicom")},
  )
  assert resp_ped.status_code == 200
  ped_data = resp_ped.json()
  assert ped_data["cohort_used"] == "pediatric"
  assert ped_data["dicom_metadata"]["patient_age_years"] == pytest.approx(1.5, abs=1e-3)
  assert ped_data["t_high"] == pytest.approx(unified_th["cohorts"]["pediatric"]["t_high"], abs=1e-4)


def test_predict_batch_triage_priority_and_limits():
  uploads = []
  bact_path = os.path.join("demo_samples", "DEMO_BACTERIA_P1514320.jpeg")
  norm_path = os.path.join("demo_samples", "DEMO_NORMAL_P171327.jpeg")

  if os.path.exists(bact_path) and os.path.exists(norm_path):
    # Put NORMAL first in upload order to verify priority sorting re-orders PNEUMONIA first
    with open(norm_path, "rb") as f:
      uploads.append(("files", ("normal_case.jpeg", io.BytesIO(f.read()), "image/jpeg")))
    with open(bact_path, "rb") as f:
      uploads.append(("files", ("pneumonia_case.jpeg", io.BytesIO(f.read()), "image/jpeg")))
  else:
    for idx in range(2):
      arr = np.random.randint(0, 255, (224, 224), dtype=np.uint8)
      buf = io.BytesIO()
      Image.fromarray(arr).save(buf, format="JPEG")
      buf.seek(0)
      uploads.append(("files", (f"scan_{idx}.jpeg", buf, "image/jpeg")))

  # Add a synthetic adult DICOM scan into the same mixed batch
  dcm_bytes = _build_synthetic_dicom_bytes(photometric="MONOCHROME1", patient_age="052Y")
  uploads.append(("files", ("adult_batch.dcm", io.BytesIO(dcm_bytes), "application/dicom")))

  resp = client.post("/predict-batch", files=uploads)
  assert resp.status_code == 200
  data = resp.json()
  assert data["count"] == len(uploads)
  assert "Model output, requires radiologist review" in data["disclaimer"]

  items = data["results"]
  assert len(items) == len(uploads)
  ranks = [item["worklist_rank"] for item in items]
  assert ranks == list(range(1, len(items) + 1))

  # Verify monotonic priority_bucket ordering (PNEUMONIA 0 -> UNCERTAIN 1 -> NORMAL 2)
  buckets = [item["priority_bucket"] for item in items]
  assert buckets == sorted(buckets)

  for item in items:
    assert "probability" in item
    assert "uncertainty_std" in item
    assert "confidence_tier" in item
    assert "dominant_zone" in item
    assert "overlay_image_base64" in item and len(item["overlay_image_base64"]) > 100
    assert "Model output, requires radiologist review" in item["screening_note"]
    assert "Model output, requires radiologist review" in item["disclaimer"]

  # Verify batch > 20 files is rejected cleanly
  too_many = []
  tiny_buf = io.BytesIO()
  Image.fromarray(np.zeros((64, 64), dtype=np.uint8)).save(tiny_buf, format="PNG")
  png_bytes = tiny_buf.getvalue()
  for i in range(21):
    too_many.append(("files", (f"s_{i}.png", io.BytesIO(png_bytes), "image/png")))
  resp_limit = client.post("/predict-batch", files=too_many)
  assert resp_limit.status_code == 400
  assert "20" in resp_limit.json()["detail"]


# ----------------- V3 PRODUCTION CALIBRATION, ONNX & AUDIT TESTS -----------------

def test_v3_metrics_and_temperature_calibration_fields():
  metrics_resp = client.get("/metrics")
  assert metrics_resp.status_code == 200
  mdata = metrics_resp.json()
  assert "v3_calibration_fairness" in mdata
  assert "v3_onnx_benchmark" in mdata
  assert "v3_nih_confounders" in mdata

  with open("models/v3/calibration_params.json", "r", encoding="utf-8") as f:
    cal_params = json.load(f)

  adult_dcm = _build_synthetic_dicom_bytes(photometric="MONOCHROME1", patient_age="045Y")
  resp = client.post(
      "/predict",
      files={"file": ("v3_cal_adult.dcm", io.BytesIO(adult_dcm), "application/dicom")},
  )
  assert resp.status_code == 200
  data = resp.json()
  assert "scan_id" in data and len(data["scan_id"]) > 8
  assert "calibrated_probability" in data
  assert "raw_probability" in data
  assert "temperature_applied" in data
  assert data["temperature_applied"] == pytest.approx(cal_params["temperatures"]["adult"], abs=1e-5)
  assert data["calibrated_t_low"] == pytest.approx(cal_params["calibrated_thresholds"]["adult"]["calibrated_t_low"], abs=1e-4)
  assert data["calibrated_t_high"] == pytest.approx(cal_params["calibrated_thresholds"]["adult"]["calibrated_t_high"], abs=1e-4)


def test_v3_onnx_fp32_runtime_and_int8_block():
  models_resp = client.get("/models")
  assert models_resp.status_code == 200
  models_map = {m["model_id"]: m for m in models_resp.json()["models"]}
  assert models_map["densenet_unified"]["onnx_available"] is True
  assert models_map["efficientnet_b0"]["onnx_available"] is True

  img = Image.fromarray(np.random.randint(30, 210, (224, 224), dtype=np.uint8))
  buf_pt = io.BytesIO()
  img.save(buf_pt, format="PNG")
  png_bytes = buf_pt.getvalue()

  r_pt = client.post(
      "/predict?model_id=densenet_unified&runtime=pytorch",
      files={"file": ("onnx_parity.png", io.BytesIO(png_bytes), "image/png")},
  )
  r_onnx = client.post(
      "/predict?model_id=densenet_unified&runtime=onnx",
      files={"file": ("onnx_parity.png", io.BytesIO(png_bytes), "image/png")},
  )
  assert r_pt.status_code == 200
  assert r_onnx.status_code == 200
  pt_data = r_pt.json()
  onnx_data = r_onnx.json()
  assert onnx_data["runtime_used"] == "onnx_fp32"
  assert abs(onnx_data["calibrated_probability"] - pt_data["calibrated_probability"]) <= 1e-3
  assert len(onnx_data["overlay_image_base64"]) > 100
  assert len(onnx_data["zone_activations"]) == 6

  # Uncalibrated INT8 must be blocked safely
  r_int8 = client.post(
      "/predict?model_id=densenet_unified&runtime=int8",
      files={"file": ("blocked.png", io.BytesIO(png_bytes), "image/png")},
  )
  assert r_int8.status_code == 400
  assert "INT8" in r_int8.json()["detail"]


def test_v3_clinician_feedback_and_audit_summary(monkeypatch, tmp_path):
  test_db = tmp_path / "test_clinical_audit.db"
  monkeypatch.setenv("CLINICAL_AUDIT_DB", str(test_db))

  r1 = client.post(
      "/feedback",
      json={
          "filename": "scan_a.dcm",
          "model_id": "densenet_unified",
          "cohort": "adult",
          "predicted_label": "PNEUMONIA",
          "probability": 0.7812,
          "confidence_tier": "High Confidence",
          "dominant_zone": "Right Lower",
          "clinician_verdict": "confirmed_ai",
          "corrected_label": "PNEUMONIA",
          "radiologist_notes": "Confirmed RLL consolidation",
      },
  )
  assert r1.status_code == 200
  d1 = r1.json()
  assert d1["status"] == "recorded"
  assert "Model output, requires radiologist review" in d1["disclaimer"]

  r2 = client.post(
      "/feedback",
      json={
          "filename": "scan_b.png",
          "model_id": "densenet_unified",
          "cohort": "adult",
          "predicted_label": "PNEUMONIA",
          "probability": 0.4510,
          "confidence_tier": "Uncertain — Priority Radiologist Review",
          "dominant_zone": "Left Lower",
          "clinician_verdict": "false_positive",
          "corrected_label": "NORMAL",
          "radiologist_notes": "Pleural thickening mimic",
      },
  )
  assert r2.status_code == 200

  summary_resp = client.get("/feedback/summary")
  assert summary_resp.status_code == 200
  s = summary_resp.json()
  assert s["total_reviewed"] == 2
  assert s["confirmed_ai_count"] == 1
  assert s["false_positive_count"] == 1
  assert s["false_negative_count"] == 0
  assert s["agreement_rate"] == pytest.approx(0.5, abs=1e-4)
  assert len(s["recent_entries"]) == 2
  assert s["recent_entries"][0]["filename"] == "scan_b.png"
  assert "Model output, requires radiologist review" in s["disclaimer"]
