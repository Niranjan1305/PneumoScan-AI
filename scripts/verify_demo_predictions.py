import os
import sys

sys.path.append('app')
from engine import PneumoScanEngine

eng = PneumoScanEngine(config_path='configs/densenet121.yaml')

print(f"Loaded Cutoff: t_low={eng.t_low}, t_high={eng.t_high}, band_empty={getattr(eng, 'band_empty', False)}")
print("=" * 80)
print(f"{'Filename':<35} | {'Tier':<20} | {'Pneumonia Prob':<15} | {'CAM Rendered'}")
print("-" * 80)

for f in sorted(os.listdir('demo_samples')):
  if f.endswith('.jpeg'):
    p = os.path.join('demo_samples', f)
    with open(p, 'rb') as fp:
      res = eng.predict(fp.read())
    cam_ok = bool((res['overlay_image'] > 0).any())
    print(f"{f:<35} | {res['badge']:<20} | {res['probability']*100:6.2f}%         | {cam_ok}")
print("=" * 80)
