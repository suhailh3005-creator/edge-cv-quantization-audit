
# Edge CV Quantization & Corruption Audit

Benchmark FP32, FP16, and dynamic INT8 ONNX Runtime builds across clean inputs and synthetic camera degradations (Gaussian noise, motion blur, low light, and JPEG compression) to evaluate latency, model footprint, and prediction stability under deployment shifts.

## Audit Status

Completed a 200-sample baseline run for `mobilenet_v3_small` (`224x224`, batch-1) on a Quadro T1000 Mobile using ONNX Runtime with `CUDAExecutionProvider` and `CPUExecutionProvider` configured.

Because `torchvision` weights predict 1,000 ImageNet-1K classes while the input stream uses CIFAR-10 test images (`0`–`9`), raw label-matched `top1_acc` is not a valid classification accuracy metric here.

Instead, this audit evaluates **quantization fidelity and prediction consistency** against the FP32 reference model using two metrics:

- **`fp32_clean_agree` (%)**: Top-1 prediction agreement with FP32 on clean (`severity 0`) inputs.
- **`fp32_cond_agree` (%)**: Top-1 prediction agreement with FP32 under the same corruption and severity level.

## Engineering Summary: `mobilenet_v3_small` (200 Samples)

- **Best speed/fidelity configuration:** FP16 (`5.142 MB`, `1.28 ms` p50 / `1.34 ms` p95) reduces model size by **48.51%** (`9.986 MB` → `5.142 MB`) with minimal latency overhead (`+0.14 ms` p50 vs. FP32) and **94.5%** clean top-1 agreement with FP32.

- **Same-condition vs. clean drift under FP16:** Across corrupted inputs, FP16 maintains **90.33%** average same-condition agreement (`fp32_cond_agree`, dropping lowest to `65.0%` at `motion_blur` severity 3), while agreement with clean FP32 predictions (`fp32_clean_agree`) drops to **23.62%** on average (`0.0%`–`0.5%` under motion blur).

- **Dynamic INT8 (`int8_dyn`) penalty:** Although `int8_dyn` shrinks the ONNX file by **73.13%** (`2.683 MB`), batch-1 inference latency degrades by **18.92x** (`21.57 ms` p50 / `22.79 ms` p95 vs. `1.14 ms` p50 for FP32) and top-1 agreement collapses (`0.0%` clean agreement; `2.08%` mean corrupted same-condition agreement). This reflects QDQ/CPU kernel overhead and uncalibrated dynamic activation quantization on depthwise-separable convolutions.

- **Next steps:** Add `resnet18` (`--samples 1000`) and evaluate calibrated static INT8 (`quantize_static`) alongside ImageNet-aligned validation labels.

## Primary Trade-Off Matrix

All values below are measured from `results/quantization_audit.csv` (`mobilenet_v3_small`, 200 samples, batch-1, `CUDAExecutionProvider,CPUExecutionProvider`).

`resnet18` rows remain pending.

| Model | Precision | Size (MB) | Configured Providers | p50 (ms) | p95 (ms) | Speedup vs. FP32 | FP32 Clean Agree (%) | Mean Corrupted Cond Agree (%) | Mean Corrupted Clean Agree (%) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mobilenet_v3_small | FP32 | 9.986 | CUDA, CPU | 1.14 | 1.20 | 1.00x | 100.00 | 100.00 | 100.00 |
| mobilenet_v3_small | FP16 | 5.142 | CUDA, CPU | 1.28 | 1.34 | 0.89x | 94.50 | 90.33 | 23.62 |
| mobilenet_v3_small | INT8 dynamic | 2.683 | CUDA, CPU | 21.57 | 22.79 | 0.05x | 0.00 | 2.08 | 0.00 |
| resnet18 | FP32 | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |
| resnet18 | FP16 | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |
| resnet18 | INT8 dynamic | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |

## Setup and Reproduction

### 1. Create an isolated environment

Create a virtual environment and install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The GPU package build must match the installed NVIDIA driver/CUDA runtime.

For CPU-only runs, replace `onnxruntime-gpu` with `onnxruntime` and pass `--cpu-only`.

### 2. Run the benchmark

Run the 200-sample MobileNetV3 baseline:

```bash
python benchmark.py \
    --model mobilenet_v3_small \
    --samples 200 \
    --out-csv results/quantization_audit.csv
```

Run the ResNet18 benchmark:

```bash
python benchmark.py \
    --model resnet18 \
    --samples 1000 \
    --out-csv results/quantization_audit.csv
```

### 3. Generate visualizations

```bash
python generate_visualizations.py \
    --csv results/quantization_audit.csv \
    --out-dir results
```

## Deliverables

Generated files under `results/`:

```text
results/
├── quantization_audit.csv
├── precision_size_latency.png
└── fp16_corruption_agreement.png
```

Exported `.onnx` models under `models/` and downloaded datasets under `data/` are excluded from version control.

## Result Fields

Each CSV row records the following fields:

| Field | Description |
| --- | --- |
| `model` | Model architecture |
| `sample_count` | Number of evaluated samples |
| `model_size_mb` | ONNX model size in MB |
| `precision` | FP32, FP16, or dynamic INT8 |
| `corruption` | Applied corruption type |
| `severity` | Corruption severity level |
| `top1_acc` | Label-matched top-1 accuracy; not meaningful for the current ImageNet/CIFAR-10 label mismatch |
| `fp32_clean_agree` | Agreement with clean FP32 predictions |
| `fp32_cond_agree` | Agreement with FP32 predictions under the same corruption condition |
| `p50_ms` | Median inference latency |
| `p95_ms` | 95th-percentile inference latency |
| `mean_ms` | Mean inference latency |
| `providers` | ONNX Runtime session's configured execution providers |

Latency is measured using batch-1 inference after 15 warmup runs and 100 timed inferences.

**Execution provider caveat:** The `providers` field records the session provider configuration, not proof that every node executed on the GPU. Dynamic INT8 quantization frequently falls back to CPU kernels even when `CUDAExecutionProvider` is listed first.

## Corruption Parameters

The following synthetic camera degradations are applied at three severity levels:

| Corruption | Severity 1 | Severity 2 | Severity 3 |
| --- | --- | --- | --- |
| Gaussian noise | std 0.04 | std 0.08 | std 0.14 |
| Motion blur | radius 2 | radius 4 | radius 7 |
| Low light | factor 0.65 | factor 0.42 | factor 0.22 |
| JPEG compression | quality 60 | quality 30 | quality 12 |

## Immediate Next Steps

1. Commit and push the following files to `edge-cv-quantization-audit`:
   - `benchmark.py`
   - `README.md`
   - `results/quantization_audit.csv`
   - `results/precision_size_latency.png`
   - `results/fp16_corruption_agreement.png`

2. Open the GitHub repository URL in an incognito tab to verify that the updated README, comparison table, and charts render correctly.

3. After verifying the repository, send out the Track 2 email drafts and update the two blank-recipient slots to **Qure.ai** and **Wobot.ai**.

---

**Project takeaway:** FP16 currently offers the best practical balance between model footprint and prediction fidelity for this MobileNetV3 baseline. Dynamic INT8 provides a smaller model but substantially worse CPU-oriented inference latency and prediction agreement. Further evaluation with calibrated static INT8 and ImageNet-aligned validation data is required before drawing deployment conclusions.
