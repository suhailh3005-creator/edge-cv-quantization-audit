# Edge CV Quantization & Corruption Audit

Empirical benchmark evaluating `FP32`, `FP16`, and `INT8` (dynamic ONNX Runtime quantization) vision models across synthetic camera corruptions, measuring inference latency and accuracy under distribution shift.

## Setup

Create a clean environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision onnx onnxruntime pillow numpy

```

If running on an NVIDIA GPU with CUDA support, install `onnxruntime-gpu` instead of `onnxruntime` (matching your CUDA runtime version).

## Quickstart

Run a fast smoke test on 200 CIFAR-10 evaluation samples:

```bash
python benchmark.py --model mobilenet_v3_small --samples 200 --img-size 224 --out-csv results/quantization_audit.csv

```

To force CPU execution regardless of available GPU providers:

```bash
python benchmark.py --model mobilenet_v3_small --samples 200 --cpu-only

```

## Corruption Test Suite

`benchmark.py` evaluates each precision tier across clean inputs plus four synthetic degradation types (seeded with `42`):

| Condition | Severity Levels Tested | Mechanism |
| --- | --- | --- |
| `clean` | `0` | Baseline resized (`224x224`) and normalized RGB images |
| `gaussian_noise` | `1`, `3` | Additive zero-mean Gaussian noise (`std` `0.04` at severity 1, `0.14` at severity 3) |
| `motion_blur` | `1`, `3` | Gaussian blur filter (`radius` `2` at severity 1, `7` at severity 3) |
| `low_light` | `2` | Brightness scaling (`factor` `0.42`) |
| `jpeg` | `3` | Lossy JPEG re-encoding (`quality` `12`) |

## Metrics Explained

Each row in `results/quantization_audit.csv` records:

* **`top1_acc`**: Top-1 classification accuracy (%) over the evaluated sample slice for that specific `(precision, corruption, severity)` pair.
* **`p50_ms` / `p95_ms` / `mean_ms**`: Single-batch inference latency in milliseconds across 100 timed runs after 15 warmup iterations (`p50_ms` = median latency; `p95_ms` = 95th-percentile tail latency).
* **`providers`**: Active ONNX Runtime execution providers used to build the session (e.g., `CUDAExecutionProvider,CPUExecutionProvider`).
