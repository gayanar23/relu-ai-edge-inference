"""
Improved Baseline Model Training
Dataset: CIFAR-10
Model: MobileNetV2 (Pretrained + Augmentation)
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import time
import os
import json

DEVICE      = torch.device("cpu")
BATCH_SIZE  = 64
EPOCHS      = 10
LR          = 3e-4
NUM_CLASSES = 10
DATA_DIR    = "./data"
MODEL_DIR   = "./models"


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, pred = out.max(1)
        correct += pred.eq(labels).sum().item()
        total   += labels.size(0)

    return total_loss / len(loader), 100. * correct / total


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    latencies = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            t0  = time.perf_counter()
            out = model(imgs)
            latencies.append((time.perf_counter() - t0) * 1000)

            _, pred = out.max(1)
            correct += pred.eq(labels).sum().item()
            total   += labels.size(0)

    return 100. * correct / total, sum(latencies) / len(latencies)


if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs("./benchmarks", exist_ok=True)

    # 🔥 BETTER AUGMENTATION
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.247, 0.243, 0.261)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.247, 0.243, 0.261)),
    ])

    print("Downloading / loading CIFAR-10 ...")

    train_set = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=transform_train)

    test_set = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=transform_test)

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 🔥 PRETRAINED MODEL (KEY CHANGE)
    model = torchvision.models.mobilenet_v2(weights="IMAGENET1K_V1")

    # Replace classifier for CIFAR-10
    model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)

    model = model.to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS)

    print(f"\n{'='*55}")
    print(f"  Training Improved MobileNetV2 (Pretrained) on CIFAR-10")
    print(f"{'='*55}")

    for epoch in range(1, EPOCHS + 1):
        t_start = time.time()

        loss, tr_acc = train_epoch(
            model, train_loader, optimizer, criterion, DEVICE)

        scheduler.step()

        elapsed = time.time() - t_start

        print(f"Epoch {epoch}/{EPOCHS}  loss={loss:.4f}  "
              f"train_acc={tr_acc:.1f}%  [{elapsed:.1f}s]")

    acc, lat = evaluate(model, test_loader, DEVICE)

    baseline_path = os.path.join(MODEL_DIR, "baseline_mobilenetv2.pth")
    torch.save(model.state_dict(), baseline_path)

    size_mb = os.path.getsize(baseline_path) / 1e6

    print(f"\n{'='*55}")
    print(f"  Baseline Results")
    print(f"{'='*55}")
    print(f"  Accuracy          : {acc:.2f}%")
    print(f"  Avg Latency/batch : {lat:.2f} ms")
    print(f"  Model Size        : {size_mb:.2f} MB")
    print(f"{'='*55}\n")

    metrics = {
        "model": "MobileNetV2-Baseline-Improved",
        "accuracy": round(acc, 2),
        "avg_latency_ms": round(lat, 2),
        "model_size_mb": round(size_mb, 2),
    }

    with open("./benchmarks/baseline_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Metrics saved -> benchmarks/baseline_metrics.json")