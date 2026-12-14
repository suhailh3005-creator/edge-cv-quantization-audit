# Edge CV Quantization & Corruption Audit

Benchmark FP32, FP16, and dynamic INT8 ONNX models across clean inputs and synthetic camera corruptions. This repository currently has no completed, semantically valid benchmark results. Do not treat the matrix below as measured data.

## Audit Status

The benchmark currently loads pretrained ImageNet-1K classifiers but compares their 1,000 output classes to CIFAR-10's labels (`0` through `9`). Those label spaces do not match, so `top1_acc` from this dataset/model pairing is not a valid classification accuracy metric. Use a labeled ImageNet-1K validation set before publishing accuracy, quantization-loss, corruption-ranking, or outreach claims.

The requested smoke run was started on a Quadro T1000 Mobile, but the CIFAR-10 archive download reached only 36.3% before it was stopped due to the host's 7% battery state. No model export, ONNX inference, benchmark CSV, or measured latency was produced. PyTorch reported CUDA available and ONNX Runtime listed TensorRT, CUDA, and CPU providers; actual provider execution was not verified.

## Engineering Summary: This Run

- Best speed/accuracy configuration: not determined.
- Actual GPU versus CPU inference: not measured; hardware and CUDA providers are available, but no ONNX inference completed.
- Quantization-induced accuracy loss: not measured.
- Most damaging corruption: not measured.
- INT8 real-time advantage: not measured. Dynamic INT8 may execute on CPU kernels, so provider availability alone cannot establish a GPU speedup.
- Track 2 takeaway: do not make a quantization or camera-robustness claim from this run. First use labels aligned to the ImageNet-1K outputs, complete the benchmark, and verify provider execution.

## Primary Trade-Off Matrix

Only measured values belong in this table. It remains intentionally unpopulated until the label-space issue is resolved and the full runs complete.

| Model | Precision | Size (MB) | Provider | p50 (ms) | p95 (ms) | Speedup | Clean Acc (%) | Corrupted Acc (%) | Delta Acc (%) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mobilenet_v3_small | FP32 | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |
| mobilenet_v3_small | FP16 | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |
| mobilenet_v3_small | INT8 dynamic | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |
| resnet18 | FP32 | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |
| resnet18 | FP16 | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |
| resnet18 | INT8 dynamic | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured | Not measured |

## Setup and Reproduction

Create an isolated environment and install the pinned direct dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The GPU package build must match the installed NVIDIA driver/CUDA runtime. For CPU-only runs, replace `onnxruntime-gpu` with `onnxruntime` and pass `--cpu-only`.

After configuring `benchmark.py` to load a labeled dataset whose targets match the selected weights' ImageNet-1K categories, run:

```bash
python benchmark.py --model mobilenet_v3_small --samples 200 --seed 42 --out-csv results/quantization_audit.csv
python benchmark.py --model resnet18 --samples 1000 --seed 42 --out-csv results/quantization_audit.csv --append
python generate_visualizations.py --csv results/quantization_audit.csv --out-dir results
```

The recommended deliverables are `results/quantization_audit.csv`, `results/pareto_latency_accuracy.png`, `results/corruption_degradation.png`, and `results/latency_p50_p95.png`. The benchmark exports ONNX files under `models/`, downloads/reads data under `data/`, and evaluates clean input plus all three severities of Gaussian noise, motion blur, low light, and JPEG compression. These data and model artifacts are excluded from version control; the CSV and PNGs belong under `results/` after a successful run. Use `--append` for subsequent models or sample sizes; appending validates the existing CSV header and fails rather than mixing incompatible schemas.

## Result Fields

Each CSV row records `model`, `sample_count`, `model_size_mb`, `precision`, `corruption`, `severity`, `top1_acc`, `p50_ms`, `p95_ms`, `mean_ms`, and the ONNX Runtime session's configured `providers`. Latency is batch-1, after 15 warmups and 100 timed inferences. The same seeded Gaussian noise is reused across precision modes. `generate_visualizations.py` creates the latency/accuracy Pareto plot, corruption degradation plot, and p50/p95 comparison from the CSV.

`providers` records session configuration, not proof that every node executed on that device. Confirm actual CUDA execution separately (for example with ONNX Runtime profiling or GPU utilization during inference) before describing results as GPU measurements. INT8 dynamic quantization may use CPU kernels even when a CUDA provider is available.

## Corruption Parameters

| Corruption | Severity 1 | Severity 2 | Severity 3 |
| --- | --- | --- | --- |
| Gaussian noise | std 0.04 | std 0.08 | std 0.14 |
| Motion blur | radius 2 | radius 4 | radius 7 |
| Low light | factor 0.65 | factor 0.42 | factor 0.22 |
| JPEG | quality 60 | quality 30 | quality 12 |
