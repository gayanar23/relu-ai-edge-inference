"""
Task 2 - Model Optimization
Techniques:
  1. Post-Training Dynamic Quantization (INT8)
  2. Structured Magnitude Pruning (30% sparsity)
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torchvision
import torchvision.transforms as transforms
import time
import os
import json

DEVICE      = torch.device("cpu")
MODEL_DIR   = "./models"
NUM_CLASSES = 10
DATA_DIR    = "./data"
BATCH_SIZE  = 32
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("./benchmarks", exist_ok=True)


def load_base_model():
    m = torchvision.models.mobilenet_v2(weights=None)
    m.classifier[1] = nn.Linear(m.last_channel, NUM_CLASSES)
    path = os.path.join(MODEL_DIR, "baseline_mobilenetv2.pth")
    if not os.path.exists(path):
        raise FileNotFoundError("Run train_baseline.py first.")
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    m.eval()
    return m


def evaluate(model, loader, label="Model"):
    model.eval()
    correct, total = 0, 0
    latencies = []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            t0  = time.perf_counter()
            out = model(imgs)
            latencies.append((time.perf_counter() - t0) * 1000)
            _, pred = out.max(1)
            correct += pred.eq(lbls).sum().item()
            total   += lbls.size(0)
    acc = 100. * correct / total
    lat = sum(latencies) / len(latencies)
    print(f"  [{label}]  Accuracy={acc:.2f}%  Avg-Latency={lat:.2f}ms")
    return acc, lat


if __name__ == "__main__":
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
    ])
    print("Loading CIFAR-10 test set ...")
    test_set    = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=transform_test)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Technique 1: Dynamic INT8 Quantization ────────────────────────────────
    print("\n" + "="*55)
    print("  Technique 1: Dynamic INT8 Quantization")
    print("="*55)

    quant_model = torch.quantization.quantize_dynamic(
        load_base_model(),
        {nn.Linear, nn.Conv2d},
        dtype=torch.qint8
    )
    quant_path = os.path.join(MODEL_DIR, "quantized_mobilenetv2.pth")
    torch.save(quant_model.state_dict(), quant_path)
    acc_q, lat_q = evaluate(quant_model, test_loader, "Quantized INT8")
    size_q = os.path.getsize(quant_path) / 1e6
    print(f"  Model size: {size_q:.2f} MB")

    # ── Technique 2: Magnitude Pruning (30%) ──────────────────────────────────
    print("\n" + "="*55)
    print("  Technique 2: Structured Magnitude Pruning (30%)")
    print("="*55)

    pruned_model = load_base_model()
    for name, module in pruned_model.named_modules():
        if isinstance(module, nn.Conv2d):
            prune.l1_unstructured(module, name="weight", amount=0.30)
            prune.remove(module, "weight")

    print("  Fine-tuning pruned model for 1 epoch ...")
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
    ])
    train_set    = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=transform_train)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    pruned_model.train()
    opt  = torch.optim.Adam(pruned_model.parameters(), lr=5e-4)
    crit = nn.CrossEntropyLoss()
    for imgs, lbls in train_loader:
        opt.zero_grad()
        loss = crit(pruned_model(imgs), lbls)
        loss.backward()
        opt.step()

    pruned_model.eval()
    pruned_path = os.path.join(MODEL_DIR, "pruned_mobilenetv2.pth")
    torch.save(pruned_model.state_dict(), pruned_path)
    acc_p, lat_p = evaluate(pruned_model, test_loader, "Pruned (30%)")
    size_p = os.path.getsize(pruned_path) / 1e6
    print(f"  Model size: {size_p:.2f} MB")

    metrics = {
        "quantized": {
            "model": "MobileNetV2-INT8-Quantized",
            "accuracy": round(acc_q, 2),
            "avg_latency_ms": round(lat_q, 2),
            "model_size_mb": round(size_q, 2),
        },
        "pruned": {
            "model": "MobileNetV2-Pruned-30pct",
            "accuracy": round(acc_p, 2),
            "avg_latency_ms": round(lat_p, 2),
            "model_size_mb": round(size_p, 2),
        },
    }
    with open("./benchmarks/optimized_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nOptimized metrics saved -> benchmarks/optimized_metrics.json")