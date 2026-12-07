import argparse
import os
import sys
import time
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.models import create_model, count_parameters
from scripts.train import ChestXRayDataset, FocalLoss


def benchmark_model(model_name, train_subset_df, data_root, cfg, device, num_epochs=1):
  print(f"\n--- Benchmarking {model_name} on {len(train_subset_df)} images ({device}) ---")
  ds = ChestXRayDataset(
      train_subset_df,
      data_root=data_root,
      img_size=cfg["dataset"]["img_size"],
      crop_margin=cfg["dataset"]["crop_margin"],
      clahe_clip=cfg["dataset"]["clahe_clip"],
      is_train=True,
  )
  batch_size = cfg["training"].get("batch_size", 16)
  loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

  pretrained = False if "custom" in model_name else True
  model = create_model(model_name, pretrained=pretrained, num_classes=2)
  model.to(device)
  param_count = count_parameters(model)

  criterion = FocalLoss(alpha=0.35, gamma=2.0)
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
  use_amp = device.type == "cuda"
  scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

  # Warm-up 1 batch
  model.train()
  for imgs, labels in loader:
    imgs, labels = imgs.to(device), labels.to(device)
    with torch.cuda.amp.autocast(enabled=use_amp):
      out = model(imgs)
      loss = criterion(out, labels)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    break

  if device.type == "cuda":
    torch.cuda.synchronize()

  # Timed epoch
  start_time = time.perf_counter()
  for imgs, labels in loader:
    imgs, labels = imgs.to(device), labels.to(device)
    optimizer.zero_grad()
    with torch.cuda.amp.autocast(enabled=use_amp):
      out = model(imgs)
      loss = criterion(out, labels)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

  if device.type == "cuda":
    torch.cuda.synchronize()
  elapsed_sec = time.perf_counter() - start_time

  return elapsed_sec, param_count


def main():
  parser = argparse.ArgumentParser(description="Benchmark 200-image epoch time and compute projected hours")
  parser.add_argument("--config", type=str, default="configs/densenet121.yaml")
  parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
  parser.add_argument("--total_epochs", type=int, default=10, help="Total training epochs (head + fine-tune)")
  args = parser.parse_args()

  with open(args.config, "r") as f:
    cfg = yaml.safe_load(f)

  if args.device == "auto":
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
  else:
    dev_str = args.device
  device = torch.device(dev_str)

  print(f"[PneumoScan Benchmark] Target device: {device} (CUDA available: {torch.cuda.is_available()})")
  if device.type == "cuda":
    print(f"[PneumoScan Benchmark] GPU: {torch.cuda.get_device_name(0)}")

  manifest_path = cfg["dataset"]["manifest_path"]
  data_root = cfg["dataset"].get("data_root", ".")
  df = pd.read_csv(manifest_path)
  train_df = df[df["split"] == "train"].copy()
  total_train_images = len(train_df)
  subset_200 = train_df.head(200).copy()

  print(f"[PneumoScan Benchmark] Total train images in dataset: {total_train_images}")
  print(f"[PneumoScan Benchmark] Benchmark sample size: {len(subset_200)} images")
  print(f"[PneumoScan Benchmark] Total planned epochs: {args.total_epochs}")

  models_to_test = ["custom_cnn", "efficientnet_b0", "resnet50"]
  results = []

  scaling_factor = total_train_images / 200.0

  for m_name in models_to_test:
    sec_200, params = benchmark_model(m_name, subset_200, data_root, cfg, device)
    proj_epoch_sec = sec_200 * scaling_factor
    proj_total_sec = proj_epoch_sec * args.total_epochs
    proj_total_hours = proj_total_sec / 3600.0

    results.append({
        "Model": m_name,
        "Parameters": params,
        "200_img_epoch_sec": round(sec_200, 2),
        "proj_full_epoch_sec": round(proj_epoch_sec, 2),
        "total_epochs": args.total_epochs,
        "proj_total_hours": round(proj_total_hours, 3),
        "exceeds_6h": proj_total_hours > 6.0,
    })

  res_df = pd.DataFrame(results)
  print("\n" + "=" * 90)
  print("BENCHMARK & PROJECTED TRAINING TIME SUMMARY:")
  print("=" * 90)
  print(res_df.to_string(index=False))
  print("=" * 90)

  any_exceeds = any(r["exceeds_6h"] for r in results)
  if any_exceeds:
    print("\n🚨 [WARNING] Projected training time exceeds 6.0 hours for one or more models!")
    print("Action required: stop and request confirmation before launching training.")
  else:
    print("\n✅ All projected model training times are well within the 6.0 hour limit.")


if __name__ == "__main__":
  main()
