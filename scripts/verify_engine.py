import os
import sys

# Add app to path
sys.path.append(os.path.abspath("app"))

from engine import PneumoScanEngine

print("Initializing engine...")
engine = PneumoScanEngine(weights_path=None)

sample_path = "demo_samples/DEMO_BACTERIA_P1514320.jpeg"
print(f"Testing on sample: {sample_path}")

with open(sample_path, "rb") as f:
    file_bytes = f.read()

res = engine.predict(file_bytes)
print("=== Prediction Result ===")
print("Triage Badge:", res["badge"])
print("Pneumonia Probability:", f"{res['probability']*100:.2f}%")
print("Recommendation:", res["recommendation"])
print("Original image shape:", res["original_image"].shape)
print("Overlay image shape:", res["overlay_image"].shape)
print("Engine test passed successfully!")
