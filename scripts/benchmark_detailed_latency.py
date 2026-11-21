import time
import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F

def benchmark_100_images():
    device = torch.device("cpu")
    print("Loading model and 100 test images for CPU latency benchmark...")
    
    # Model as instantiated in app/engine.py
    model = timm.create_model("densenet121", pretrained=True, num_classes=2)
    model.to(device)
    model.eval()
    
    target_layer = model.features.denseblock4
    grads_holder = []
    acts_holder = []
    
    def forward_hook(module, inp, out):
        acts_holder.append(out)
    def backward_hook(module, grad_in, grad_out):
        grads_holder.append(grad_out[0])
        
    target_layer.register_forward_hook(forward_hook)
    target_layer.register_full_backward_hook(backward_hook)
    
    # Load 100 images from patient_aware_splits
    df = pd.read_csv("data/patient_aware_splits.csv")
    test_df = df[df["split"] == "test"].head(100)
    
    forward_times = []
    gradcam_times = []
    preprocess_times = []
    total_times = []
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    
    for idx, row in test_df.iterrows():
        t_start_total = time.perf_counter()
        
        # 1. Preprocess
        t0 = time.perf_counter()
        img = cv2.imread(row["filepath"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros((224, 224), dtype=np.uint8)
        h, w = img.shape
        img = img[int(h*0.05):int(h*0.95), int(w*0.05):int(w*0.95)]
        img = clahe.apply(img)
        resized = cv2.resize(img, (224, 224))
        tensor = np.stack([resized] * 3, axis=-1).astype(np.float32) / 255.0
        tensor = (tensor - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        tensor = torch.tensor(tensor, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)
        t_prep = (time.perf_counter() - t0) * 1000.0
        preprocess_times.append(t_prep)
        
        # 2. Forward pass only
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(tensor)
            prob = F.softmax(out, dim=1)[0, 1].item()
        t_fwd = (time.perf_counter() - t0) * 1000.0
        forward_times.append(t_fwd)
        
        # 3. Grad-CAM++ only
        grads_holder.clear()
        acts_holder.clear()
        
        t0 = time.perf_counter()
        tensor_cam = tensor.clone().detach().requires_grad_(True)
        out_cam = model(tensor_cam)
        score = out_cam[0, 1]
        model.zero_grad()
        score.backward()
        
        grads = grads_holder[0][0]
        acts = acts_holder[0][0]
        
        grads_2 = grads ** 2
        grads_3 = grads ** 3
        sum_acts = torch.sum(acts, dim=(1, 2), keepdim=True)
        denom = 2 * grads_2 + sum_acts * grads_3
        denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
        alpha = grads_2 / denom
        weights = torch.sum(alpha * F.relu(grads), dim=(1, 2), keepdim=True)
        cam = torch.sum(weights * acts, dim=0)
        cam = F.relu(cam).detach().numpy()
        cam = cv2.resize(cam, (224, 224))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)
        
        # Color mapping + overlay
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        base_rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        overlay = cv2.addWeighted(base_rgb, 0.65, heatmap, 0.35, 0)
        t_cam = (time.perf_counter() - t0) * 1000.0
        gradcam_times.append(t_cam)
        
        t_tot = (time.perf_counter() - t_start_total) * 1000.0
        total_times.append(t_tot)

    print("\n=== LATENCY BENCHMARK OVER 100 REAL IMAGES ON CPU ===")
    print(f"Forward Pass Only:        Mean = {np.mean(forward_times):.2f} ms | Median = {np.median(forward_times):.2f} ms | P95 = {np.percentile(forward_times, 95):.2f} ms | Min = {np.min(forward_times):.2f} ms | Max = {np.max(forward_times):.2f} ms")
    print(f"Grad-CAM++ (Backprop+CAM): Mean = {np.mean(gradcam_times):.2f} ms | Median = {np.median(gradcam_times):.2f} ms | P95 = {np.percentile(gradcam_times, 95):.2f} ms | Min = {np.min(gradcam_times):.2f} ms | Max = {np.max(gradcam_times):.2f} ms")
    print(f"Preprocessing (CLAHE):    Mean = {np.mean(preprocess_times):.2f} ms | Median = {np.median(preprocess_times):.2f} ms | P95 = {np.percentile(preprocess_times, 95):.2f} ms")
    print(f"Full End-to-End Pipeline: Mean = {np.mean(total_times):.2f} ms | Median = {np.median(total_times):.2f} ms | P95 = {np.percentile(total_times, 95):.2f} ms")

if __name__ == "__main__":
    benchmark_100_images()
