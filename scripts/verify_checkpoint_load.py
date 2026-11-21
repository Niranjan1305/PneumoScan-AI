import sys
import os

sys.path.append(os.path.abspath("app"))
from engine import PneumoScanEngine

def verify():
    print("[Verification] Initializing PneumoScanEngine...")
    engine = PneumoScanEngine(config_path="configs/densenet121.yaml")

    print("[Verification] Weights source loaded:", engine.weights_source)
    assert os.path.exists("models/best_densenet.pth"), "Error: models/best_densenet.pth missing!"
    assert engine.weights_source == "models/best_densenet.pth", "Error: engine did not load models/best_densenet.pth!"

    sample_path = "demo_samples/DEMO_BACTERIA_P1514320.jpeg"
    print(f"[Verification] Running test prediction on: {sample_path}")
    with open(sample_path, "rb") as f:
        sample_bytes = f.read()

    res = engine.predict(sample_bytes)
    print("[Verification] SUCCESS: Checkpoint loaded with zero key errors!")
    print(f"  Triage Badge:           {res['badge']}")
    print(f"  Pneumonia Probability:  {res['probability']*100:.2f}%")
    print(f"  Normal Probability:     {res['normal_probability']*100:.2f}%")
    print(f"  Active Thresholds:      T_low={res['t_low']}, T_high={res['t_high']}")
    print(f"  Overlay Image Shape:    {res['overlay_image'].shape}")
    print(f"  Weights Provenance:     {res['weights_source']}")

if __name__ == "__main__":
    verify()
