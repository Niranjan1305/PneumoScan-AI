import os

# Fix CPU thread count before importing torch / onnxruntime for reproducible CPU benchmarking
CPU_THREADS = 4
os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
os.environ["MKL_NUM_THREADS"] = str(CPU_THREADS)

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
import pandas as pd
from sklearn.metrics import roc_auc_score
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class TestEvalDataset(Dataset):
  """Deterministic test preprocessing (5% border crop + CLAHE + 224x224 + ImageNet RGB norm)."""

  def __init__(self, df: pd.DataFrame, img_size: int = 224, crop_margin: float = 0.05, clahe_clip: float = 2.0):
    self.df = df.reset_index(drop=True)
    self.img_size = img_size
    self.crop_margin = crop_margin
    self.clahe_clip = clahe_clip
    self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

  def __len__(self) -> int:
    return len(self.df)

  def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
    row = self.df.iloc[idx]
    img = cv2.imread(row["filepath"], cv2.IMREAD_GRAYSCALE)
    if img is None:
      raise FileNotFoundError(f"Unable to read image: {row['filepath']}")

    h, w = img.shape[:2]
    top = int(h * self.crop_margin)
    bottom = int(h * (1.0 - self.crop_margin))
    left = int(w * self.crop_margin)
    right = int(w * (1.0 - self.crop_margin))
    if bottom > top and right > left:
      img = img[top:bottom, left:right]

    if self.clahe_clip > 0:
      clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
      img = clahe.apply(img)

    img = cv2.resize(img, (self.img_size, self.img_size))
    tensor = np.stack([img] * 3, axis=-1).astype(np.float32) / 255.0
    tensor = (tensor - self.mean) / self.std
    tensor = torch.from_numpy(tensor).permute(2, 0, 1)
    return tensor, int(row["label"])


def _mb(path: str) -> float:
  return round(os.path.getsize(path) / (1024.0 * 1024.0), 4)


def export_fp32_and_int8_onnx(
    arch: str,
    weights_path: str,
    fp32_out: str,
    int8_out: str,
) -> nn.Module:
  model = timm.create_model(arch, pretrained=False, num_classes=2)
  state = torch.load(weights_path, map_location="cpu", weights_only=True)
  model.load_state_dict(state)
  model.eval()

  os.makedirs(os.path.dirname(fp32_out), exist_ok=True)
  dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
  torch.onnx.export(
      model,
      dummy,
      fp32_out,
      opset_version=17,
      input_names=["input"],
      output_names=["logits"],
      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
      dynamo=False,
  )
  onnx_model = onnx.load(fp32_out)
  onnx.checker.check_model(onnx_model)

  with tempfile.TemporaryDirectory() as tmpdir:
    prep_path = os.path.join(tmpdir, f"{arch}_prep.onnx")
    quant_pre_process(fp32_out, prep_path, skip_symbolic_shape=False)
    quantize_dynamic(prep_path, int8_out, weight_type=QuantType.QUInt8)

  onnx.checker.check_model(onnx.load(int8_out))
  return model


def create_ort_session(onnx_path: str, num_threads: int = CPU_THREADS) -> ort.InferenceSession:
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = num_threads
  opts.inter_op_num_threads = 1
  opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
  return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def benchmark_pytorch_cpu(
    model: nn.Module,
    sample_x1: torch.Tensor,
    sample_x5: torch.Tensor,
    warmup: int = 20,
    runs_single: int = 200,
    runs_tta: int = 50,
) -> Dict[str, float]:
  with torch.no_grad():
    for _ in range(warmup):
      _ = model(sample_x1)

    single_ms: List[float] = []
    for _ in range(runs_single):
      t0 = time.perf_counter()
      _ = model(sample_x1)
      single_ms.append((time.perf_counter() - t0) * 1000.0)

    for _ in range(10):
      _ = model(sample_x5)

    tta_ms: List[float] = []
    for _ in range(runs_tta):
      t0 = time.perf_counter()
      _ = model(sample_x5)
      tta_ms.append((time.perf_counter() - t0) * 1000.0)

  return {
      "single_p50_ms": round(float(np.percentile(single_ms, 50)), 3),
      "single_p95_ms": round(float(np.percentile(single_ms, 95)), 3),
      "single_mean_ms": round(float(np.mean(single_ms)), 3),
      "tta_5pass_p50_ms": round(float(np.percentile(tta_ms, 50)), 3),
      "tta_5pass_p95_ms": round(float(np.percentile(tta_ms, 95)), 3),
  }


def benchmark_ort_cpu(
    session: ort.InferenceSession,
    sample_x1_np: np.ndarray,
    sample_x5_np: np.ndarray,
    warmup: int = 20,
    runs_single: int = 200,
    runs_tta: int = 50,
) -> Dict[str, float]:
  input_name = session.get_inputs()[0].name

  for _ in range(warmup):
    _ = session.run(None, {input_name: sample_x1_np})

  single_ms: List[float] = []
  for _ in range(runs_single):
    t0 = time.perf_counter()
    _ = session.run(None, {input_name: sample_x1_np})
    single_ms.append((time.perf_counter() - t0) * 1000.0)

  for _ in range(10):
    _ = session.run(None, {input_name: sample_x5_np})

  tta_ms: List[float] = []
  for _ in range(runs_tta):
    t0 = time.perf_counter()
    _ = session.run(None, {input_name: sample_x5_np})
    tta_ms.append((time.perf_counter() - t0) * 1000.0)

  return {
      "single_p50_ms": round(float(np.percentile(single_ms, 50)), 3),
      "single_p95_ms": round(float(np.percentile(single_ms, 95)), 3),
      "single_mean_ms": round(float(np.mean(single_ms)), 3),
      "tta_5pass_p50_ms": round(float(np.percentile(tta_ms, 50)), 3),
      "tta_5pass_p95_ms": round(float(np.percentile(tta_ms, 95)), 3),
  }


def logits_to_pos_prob_np(logits: np.ndarray) -> np.ndarray:
  scaled = logits.astype(np.float64)
  scaled -= np.max(scaled, axis=1, keepdims=True)
  exps = np.exp(scaled)
  return (exps / np.sum(exps, axis=1, keepdims=True))[:, 1]


def main():
  parser = argparse.ArgumentParser(description="PneumoScan AI v3.0 ONNX Export, INT8 Quantization & CPU Benchmark")
  parser.add_argument("--manifest", default="data/unified_splits.csv")
  parser.add_argument("--out_json", default="results/v3/onnx_benchmark.json")
  parser.add_argument("--warmup", type=int, default=20)
  parser.add_argument("--runs_single", type=int, default=200)
  parser.add_argument("--runs_tta", type=int, default=50)
  args = parser.parse_args()

  torch.set_num_threads(CPU_THREADS)
  print(f"[ONNX Benchmark] Fixed CPU Threads: OMP_NUM_THREADS={CPU_THREADS}")

  specs = [
      {
          "model_key": "densenet_unified",
          "arch": "densenet121",
          "weights_path": "models/v2/densenet_unified.pth",
          "fp32_onnx": "models/v3/densenet_unified_fp32.onnx",
          "int8_onnx": "models/v3/densenet_unified_int8.onnx",
      },
      {
          "model_key": "efficientnet_b0",
          "arch": "efficientnet_b0",
          "weights_path": "models/best_efficientnet_b0.pth",
          "fp32_onnx": "models/v3/efficientnet_b0_fp32.onnx",
          "int8_onnx": "models/v3/efficientnet_b0_int8.onnx",
      },
  ]

  loaded_models: Dict[str, Dict[str, Any]] = {}
  rng = np.random.default_rng(42)
  sample_x1_np = rng.standard_normal((1, 3, 224, 224), dtype=np.float32)
  sample_x5_np = rng.standard_normal((5, 3, 224, 224), dtype=np.float32)
  sample_x1_t = torch.from_numpy(sample_x1_np)
  sample_x5_t = torch.from_numpy(sample_x5_np)

  for sp in specs:
    key = sp["model_key"]
    print(f"\n--- Exporting & Quantizing {key} ({sp['arch']}) ---")
    pt_model = export_fp32_and_int8_onnx(
        sp["arch"], sp["weights_path"], sp["fp32_onnx"], sp["int8_onnx"]
    )
    sess_fp32 = create_ort_session(sp["fp32_onnx"])
    sess_int8 = create_ort_session(sp["int8_onnx"])

    print(f"[Benchmark CPU] {key}: PyTorch FP32 ({args.warmup} warmup, {args.runs_single} single, {args.runs_tta} TTA)...")
    bench_pt = benchmark_pytorch_cpu(pt_model, sample_x1_t, sample_x5_t, args.warmup, args.runs_single, args.runs_tta)
    print(f"[Benchmark CPU] {key}: ONNX FP32...")
    bench_fp32 = benchmark_ort_cpu(sess_fp32, sample_x1_np, sample_x5_np, args.warmup, args.runs_single, args.runs_tta)
    print(f"[Benchmark CPU] {key}: ONNX INT8 (QUInt8)...")
    bench_int8 = benchmark_ort_cpu(sess_int8, sample_x1_np, sample_x5_np, args.warmup, args.runs_single, args.runs_tta)

    loaded_models[key] = {
        "spec": sp,
        "pt_model": pt_model,
        "sess_fp32": sess_fp32,
        "sess_int8": sess_int8,
        "bench_pt": bench_pt,
        "bench_fp32": bench_fp32,
        "bench_int8": bench_int8,
        "probs": {"pytorch_fp32": [], "onnx_fp32": [], "onnx_int8": []},
    }

  # Evaluate all 6 variants in a single pass across split == 'test' (n=4,773)
  df = pd.read_csv(args.manifest)
  test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
  print(f"\n[Test Accuracy & Drift Evaluation] Evaluating all 6 variants on test split (n={len(test_df)})...")
  dataset = TestEvalDataset(test_df)
  loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4)

  y_true_parts: List[np.ndarray] = []
  with torch.no_grad():
    for x_t, y_t in tqdm(loader, desc="Scoring Test Split (n=4773)", ncols=95):
      x_np = x_t.numpy()
      y_true_parts.append(y_t.numpy())
      for key, bundle in loaded_models.items():
        pt_logits = bundle["pt_model"](x_t).numpy()
        fp32_in = bundle["sess_fp32"].get_inputs()[0].name
        int8_in = bundle["sess_int8"].get_inputs()[0].name
        fp32_logits = bundle["sess_fp32"].run(None, {fp32_in: x_np})[0]
        int8_logits = bundle["sess_int8"].run(None, {int8_in: x_np})[0]

        bundle["probs"]["pytorch_fp32"].append(logits_to_pos_prob_np(pt_logits))
        bundle["probs"]["onnx_fp32"].append(logits_to_pos_prob_np(fp32_logits))
        bundle["probs"]["onnx_int8"].append(logits_to_pos_prob_np(int8_logits))

  y_true = np.concatenate(y_true_parts, axis=0)
  ped_mask = (test_df["cohort"] == "pediatric").values
  adult_mask = (test_df["cohort"] == "adult").values

  variants_report: List[Dict[str, Any]] = []
  models_summary: Dict[str, Any] = {}

  for key, bundle in loaded_models.items():
    sp = bundle["spec"]
    p_pt = np.concatenate(bundle["probs"]["pytorch_fp32"], axis=0)
    p_fp32 = np.concatenate(bundle["probs"]["onnx_fp32"], axis=0)
    p_int8 = np.concatenate(bundle["probs"]["onnx_int8"], axis=0)

    pt_size = _mb(sp["weights_path"])
    fp32_size = _mb(sp["fp32_onnx"])
    int8_size = _mb(sp["int8_onnx"])

    pt_p50 = bundle["bench_pt"]["single_p50_ms"]

    def build_entry(runtime_label: str, path: str, size_mb: float, bench: Dict[str, float], probs: np.ndarray):
      drift = np.abs(p_pt - probs)
      auc_combined = float(roc_auc_score(y_true, probs))
      auc_ped = float(roc_auc_score(y_true[ped_mask], probs[ped_mask]))
      auc_adult = float(roc_auc_score(y_true[adult_mask], probs[adult_mask]))
      return {
          "model_key": key,
          "architecture": sp["arch"],
          "runtime": runtime_label,
          "artifact_path": path,
          "disk_size_mb": size_mb,
          "compression_vs_pytorch": round(pt_size / size_mb, 2),
          "single_scan_p50_ms": bench["single_p50_ms"],
          "single_scan_p95_ms": bench["single_p95_ms"],
          "single_scan_mean_ms": bench["single_mean_ms"],
          "speedup_vs_pytorch_fp32": round(pt_p50 / bench["single_p50_ms"], 2),
          "tta_5pass_p50_ms": bench["tta_5pass_p50_ms"],
          "tta_5pass_p95_ms": bench["tta_5pass_p95_ms"],
          "tta_speedup_vs_pytorch_fp32": round(bundle["bench_pt"]["tta_5pass_p50_ms"] / bench["tta_5pass_p50_ms"], 2),
          "test_auc_combined": round(auc_combined, 4),
          "test_auc_pediatric": round(auc_ped, 4),
          "test_auc_adult": round(auc_adult, 4),
          "max_abs_prob_drift": round(float(np.max(drift)), 6),
          "mean_abs_prob_drift": round(float(np.mean(drift)), 6),
      }

    e_pt = build_entry("PyTorch FP32", sp["weights_path"], pt_size, bundle["bench_pt"], p_pt)
    e_fp32 = build_entry("ONNX FP32 (opset 17)", sp["fp32_onnx"], fp32_size, bundle["bench_fp32"], p_fp32)
    e_int8 = build_entry("ONNX INT8 (QUInt8)", sp["int8_onnx"], int8_size, bundle["bench_int8"], p_int8)
    variants_report.extend([e_pt, e_fp32, e_int8])
    models_summary[key] = {
        "pytorch_fp32": e_pt,
        "onnx_fp32": e_fp32,
        "onnx_int8": e_int8,
    }

  output = {
      "timestamp": datetime.now().isoformat(),
      "benchmark_config": {
          "execution_provider": "CPUExecutionProvider",
          "omp_num_threads": CPU_THREADS,
          "warmup_runs": args.warmup,
          "timed_single_runs": args.runs_single,
          "timed_tta_runs": args.runs_tta,
          "onnx_opset": 17,
          "quantization_method": "onnxruntime.quantization.quantize_dynamic (QuantType.QUInt8)",
          "test_split_manifest": args.manifest,
          "test_samples_evaluated": int(len(test_df)),
          "pediatric_test_samples": int(np.sum(ped_mask)),
          "adult_test_samples": int(np.sum(adult_mask)),
      },
      "variants": variants_report,
      "by_model": models_summary,
  }

  os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
  with open(args.out_json, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)
  print(f"\n[Saved] ONNX benchmark results saved to {args.out_json}")
  print(json.dumps(output, indent=2))


if __name__ == "__main__":
  main()
