import io
import os
import sys
from fastapi.testclient import TestClient
import numpy as np
import pytest
from PIL import Image

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.backend.main import app

client = TestClient(app)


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
  # Create payload larger than 15MB (e.g. 15.5 MB)
  oversized_bytes = b"0" * (16 * 1024 * 1024)
  buf = io.BytesIO(oversized_bytes)
  response = client.post(
      "/predict",
      files={"file": ("large_scan.png", buf, "image/png")},
  )
  assert response.status_code == 413
  assert "Payload too large" in response.json()["detail"]
