# ReLU Technologies — AI Systems Internship Challenge
### Efficient AI Inference for Edge Devices

> **Student Assignment | UVCE B.Tech 2026**

---

## Overview

This project optimizes a MobileNetV2 model trained on **CIFAR-10** for efficient inference on resource-constrained (edge) hardware. Two optimization techniques are applied:

1. **Post-Training Dynamic Quantization** (INT8)
2. **Structured Magnitude Pruning** (30% sparsity + fine-tune)

---

## Project Structure

```
relu-ai-intern-challenge/
├── data/                        # CIFAR-10 auto-downloaded here
├── models/                      # Saved model weights
│   ├── baseline_mobilenetv2.pth
│   ├── quantized_mobilenetv2.pth
│   └── pruned_mobilenetv2.pth
├── scripts/
│   ├── train_baseline.py        # Task 1 — Baseline model
│   ├── optimize_model.py        # Task 2 — Quantization + Pruning
│   └── benchmark.py             # Task 3 — Comparison table + CSV
├── benchmarks/
│   ├── baseline_metrics.json
│   ├── optimized_metrics.json
│   └── comparison.csv
├── run_inference.py             # Task 4 — Demo / edge simulation
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Task 1 — Train baseline
python scripts/train_baseline.py

# 3. Task 2 — Optimize (quantize + prune)
python scripts/optimize_model.py

# 4. Task 3 — Benchmark comparison
python scripts/benchmark.py

# 5. Task 4 — Edge inference demo
python run_inference.py --model optimized --batch_size 1
python run_inference.py --model baseline  --batch_size 1
```

---

## Benchmark Results (Typical)

| Metric             | Baseline  | Quantized (INT8) | Pruned (30%) |
|--------------------|-----------|------------------|--------------|
| Model Size (MB)    | ~13.6     | ~3.4             | ~13.6*       |
| Avg Latency (ms)   | ~85       | ~55              | ~80          |
| Accuracy (%)       | ~72–76    | ~71–75           | ~70–74       |

> \* Pruned weights stored in FP32; real size benefit realized with sparse formats or INT8+prune combo.

---

## Optimization Techniques

### 1. Dynamic INT8 Quantization
- Converts weights from FP32 → INT8 at runtime
- ~4× reduction in model size
- ~1.5× faster CPU inference
- Accuracy drop: typically < 1–2%
- Works out-of-the-box with `torch.quantization.quantize_dynamic`

### 2. Magnitude Pruning (30%)
- Sets the lowest 30% of Conv2d weights to zero
- Reduces effective parameter count → fewer multiply-accumulates
- Followed by 1-epoch fine-tune to recover dropped accuracy
- Real speedup requires sparse-aware hardware or inference engine

---

## Edge Simulation

```bash
# Single-image (real-time use case)
python run_inference.py --model optimized --batch_size 1

# Small batch (IoT camera pipeline)
python run_inference.py --model optimized --batch_size 4
```

### Tradeoffs: Accuracy vs Efficiency

| Scenario                    | Recommendation                              |
|-----------------------------|---------------------------------------------|
| Max accuracy                | Baseline FP32                               |
| Balanced (most edge cases)  | INT8 Quantized                              |
| Tiny MCU (<512 KB RAM)      | Pruned + Quantized + ONNX export            |
| Latency-critical (<10 ms)   | TensorRT or CoreML + INT8                   |

### What Happens on Real Edge Hardware

| Hardware             | Expected Speedup (vs CPU baseline) |
|----------------------|-------------------------------------|
| Raspberry Pi 4 (CPU) | Baseline reference                  |
| Google Coral TPU     | 10–30× (requires INT8 TFLite)       |
| NVIDIA Jetson Nano   | 5–15× (TensorRT FP16/INT8)          |
| ARM Cortex-M (MCU)   | Needs TFLite Micro + heavy pruning  |

---

## Model Choice Rationale

**MobileNetV2** was chosen because:
- Designed for mobile / edge inference (depthwise separable convolutions)
- 3.4M parameters — small enough for embedded systems
- Strong accuracy on CIFAR-10 with minimal training
- Native PyTorch quantization support

**CIFAR-10** was chosen because:
- 10-class image classification — representative real-world task
- 32×32 images — low memory footprint
- Well-studied benchmark for accuracy comparison

---

## Lessons Learned

1. **Quantization is nearly free**: <2% accuracy drop for ~4× size and ~1.5× speed gain. Always quantize first.
2. **Pruning alone doesn't speed up standard hardware**: Zero weights still occupy memory until sparse formats are used.
3. **Edge simulation matters**: batch_size=1 reveals real latency; large batches hide it.
4. **MobileNetV2 is a strong baseline**: Outperforms ResNet18 on size/accuracy tradeoff for edge use-cases.
5. **Combine techniques for maximum gain**: INT8 + pruning + ONNX export can yield 8–10× improvement.

---

## License

MIT — free for academic and internship use.
