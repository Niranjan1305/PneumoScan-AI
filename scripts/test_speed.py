import time
import torch
import timm

print("Benchmarking forward/backward pass on CPU...")
device = torch.device("cpu")
model = timm.create_model("densenet121", pretrained=True, num_classes=2)
model.to(device)

x = torch.randn(8, 3, 224, 224, device=device)
t0 = time.time()
out = model(x)
loss = out.sum()
loss.backward()
t1 = time.time()
print(f"Batch size 8 forward + backward took: {t1 - t0:.3f} seconds ({8 / (t1 - t0):.1f} imgs/sec)")

# Also test forward-only for inference
t0 = time.time()
with torch.no_grad():
    out = model(x[:1])
t1 = time.time()
print(f"Single image inference latency: {(t1 - t0)*1000:.1f} ms")
