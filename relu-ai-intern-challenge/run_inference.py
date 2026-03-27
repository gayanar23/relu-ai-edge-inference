"""
Task 4 - Edge Simulation Demo Script
Usage:
    python run_inference.py --model baseline
    python run_inference.py --model optimized
    python run_inference.py --model optimized --batch_size 1
"""

import argparse
import time
import os
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

# ── CLI ────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="ReLU AI Inference Demo")
parser.add_argument("--model",      choices=["baseline", "optimized"], default="optimized",
                    help="Which model to run (default: optimized)")
parser.add_argument("--batch_size", type=int, default=1,
                    help="Batch size — keep ≤4 for edge simulation (default: 1)")
parser.add_argument("--num_batches", type=int, default=50,
                    help="How many batches to benchmark (default: 50)")
args = parser.parse_args()

DEVICE      = torch.device("cpu")   # Edge: CPU-only
MODEL_DIR   = "./models"
NUM_CLASSES = 10
DATA_DIR    = "./data"

CLASSES = ["airplane","automobile","bird","cat","deer",
           "dog","frog","horse","ship","truck"]

# ── Dataset ────────────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
])
test_set    = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=transform)
test_loader = torch.utils.data.DataLoader(
    test_set, batch_size=args.batch_size, shuffle=True, num_workers=0)

# ── Load model ─────────────────────────────────────────────────────────────────
def build_model():
    m = torchvision.models.mobilenet_v2(weights=None)
    m.classifier[1] = nn.Linear(m.last_channel, NUM_CLASSES)
    return m

if args.model == "baseline":
    path  = os.path.join(MODEL_DIR, "baseline_mobilenetv2.pth")
    label = "MobileNetV2 Baseline"
    model = build_model()
    model.load_state_dict(torch.load(path, map_location=DEVICE))
else:
    # Use quantized model for "optimized"
    path  = os.path.join(MODEL_DIR, "quantized_mobilenetv2.pth")
    label = "MobileNetV2 Quantized (INT8)"
    base  = build_model()
    model = torch.quantization.quantize_dynamic(base, {nn.Linear, nn.Conv2d}, dtype=torch.qint8)
    model.load_state_dict(torch.load(path, map_location=DEVICE))

model.eval()
size_mb = os.path.getsize(path) / 1e6

print(f"\n{'='*55}")
print(f"  ReLU Technologies — Edge Inference Demo")
print(f"  Model      : {label}")
print(f"  Batch size : {args.batch_size}  (edge simulation)")
print(f"  Device     : CPU only")
print(f"  Model size : {size_mb:.2f} MB")
print(f"{'='*55}\n")

# ── Inference loop ─────────────────────────────────────────────────────────────
latencies, correct, total = [], 0, 0

with torch.no_grad():
    for i, (imgs, labels) in enumerate(test_loader):
        if i >= args.num_batches:
            break
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        t0  = time.perf_counter()
        out = model(imgs)
        lat = (time.perf_counter() - t0) * 1000
        latencies.append(lat)
        _, pred = out.max(1)
        correct += pred.eq(labels).sum().item()
        total   += labels.size(0)
        if i < 5:      # Print first 5 batches live
            pred_class = CLASSES[pred[0].item()]
            true_class = CLASSES[labels[0].item()]
            tick = "✓" if pred[0] == labels[0] else "✗"
            print(f"  Batch {i+1:03d} | pred={pred_class:<12} true={true_class:<12} {tick}  [{lat:.1f}ms]")

# ── Summary ────────────────────────────────────────────────────────────────────
avg_lat = sum(latencies) / len(latencies)
p95_lat = sorted(latencies)[int(0.95 * len(latencies))]
acc     = 100. * correct / total

print(f"\n{'='*55}")
print(f"  Results over {total} samples")
print(f"  Accuracy          : {acc:.2f}%")
print(f"  Avg latency/batch : {avg_lat:.2f} ms")
print(f"  P95 latency/batch : {p95_lat:.2f} ms")
print(f"  Throughput        : {1000 / avg_lat * args.batch_size:.1f} images/s")
print(f"{'='*55}")

print("""
Tradeoff Analysis:
──────────────────────────────────────────────────────
• Quantization (INT8) reduces model size by ~4x with
  <1-2% accuracy drop.  Ideal for MCUs / Cortex-A cores.
• Pruning (30%) sparsity reduces FLOPS; needs sparse
  hardware (or NEON/SVE masks) for real speedup.
• Batch size=1 maximises low-latency single-image use-
  case; batch=8 maximises throughput on edge NPU.
• On real edge HW (RPi 4 / Coral TPU):
    - INT8 quantized: ~3-8x faster than FP32
    - Pruned + quantized: potential 10x size reduction
──────────────────────────────────────────────────────
""")
