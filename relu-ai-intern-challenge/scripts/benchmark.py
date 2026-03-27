"""
Task 3 - Benchmarking
Compares baseline vs optimized models and generates a CSV + console table.
"""

import json
import os
import csv

BENCH_DIR = "./benchmarks"

def load(path):
    with open(path) as f:
        return json.load(f)

baseline   = load(os.path.join(BENCH_DIR, "baseline_metrics.json"))
optimized  = load(os.path.join(BENCH_DIR, "optimized_metrics.json"))

rows = [
    ("Metric",          "Baseline",                "Quantized (INT8)",                 "Pruned (30%)"),
    ("Model",           baseline["model"],          optimized["quantized"]["model"],     optimized["pruned"]["model"]),
    ("Accuracy (%)",    baseline["accuracy"],        optimized["quantized"]["accuracy"],  optimized["pruned"]["accuracy"]),
    ("Latency (ms)",    baseline["avg_latency_ms"], optimized["quantized"]["avg_latency_ms"], optimized["pruned"]["avg_latency_ms"]),
    ("Size (MB)",       baseline["model_size_mb"],  optimized["quantized"]["model_size_mb"],  optimized["pruned"]["model_size_mb"]),
]

# ── Console table ─────────────────────────────────────────────────────────────
col_w = [22, 28, 28, 28]
sep   = "+" + "+".join("-" * w for w in col_w) + "+"
header = True
print("\n" + "="*60)
print("  Benchmarking Report — ReLU Technologies AI Challenge")
print("="*60)
print(sep)
for row in rows:
    line = "|" + "|".join(str(v).center(col_w[i]) for i, v in enumerate(row)) + "|"
    print(line)
    if header:
        print(sep)
        header = False
print(sep)

# ── Savings summary ───────────────────────────────────────────────────────────
def pct_change(old, new, lower_better=True):
    ch = (new - old) / old * 100
    direction = "↓" if lower_better else "↑"
    arrow     = direction if (ch < 0 and lower_better) or (ch > 0 and not lower_better) else "⚠"
    return f"{ch:+.1f}% {arrow}"

print("\n  Savings vs Baseline:")
print(f"  {'':30} {'Quantized':>12}  {'Pruned':>12}")
print(f"  {'Accuracy change':30} {pct_change(baseline['accuracy'], optimized['quantized']['accuracy'], lower_better=False):>12}  {pct_change(baseline['accuracy'], optimized['pruned']['accuracy'], lower_better=False):>12}")
print(f"  {'Latency reduction':30} {pct_change(baseline['avg_latency_ms'], optimized['quantized']['avg_latency_ms']):>12}  {pct_change(baseline['avg_latency_ms'], optimized['pruned']['avg_latency_ms']):>12}")
print(f"  {'Model size reduction':30} {pct_change(baseline['model_size_mb'], optimized['quantized']['model_size_mb']):>12}  {pct_change(baseline['model_size_mb'], optimized['pruned']['model_size_mb']):>12}")
print()

# ── CSV export ────────────────────────────────────────────────────────────────
csv_path = os.path.join(BENCH_DIR, "comparison.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    for row in rows:
        writer.writerow(row)
print(f"  CSV saved → {csv_path}")
