# Edge CV Quantization Audit

This repository benchmarks pretrained MobileNetV3-Small and ResNet18 ONNX models in FP32, FP16, dynamic INT8, and static INT8. It records clean and corrupted top-1 accuracy, prediction agreement, model size, batch-1 latency, and ONNX Runtime operator-provider assignments and `Memcpy` node counts.

## Environment & CUDA Runtime Setup

Install dependencies in an isolated environment and ensure ONNX Runtime's `CUDAExecutionProvider` can locate cuDNN libraries when running GPU benchmarks:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

```

If cuDNN is installed inside `.venv` (for example `libcudnn.so.9` under `.venv/lib/python3.12/site-packages/nvidia/cudnn/lib/`) and `LD_LIBRARY_PATH` is unset, export the library paths and ensure `libcudnn.so` resolves before running CUDA sessions:

```bash
export LD_LIBRARY_PATH="$(echo .venv/lib/python3.12/site-packages/nvidia/*/lib \vert{} tr ' ' ':'):$LD_LIBRARY_PATH"
ln -sf libcudnn.so.9 .venv/lib/python3.12/site-packages/nvidia/cudnn/lib/libcudnn.so

```

Use `--cpu-only` when forcing `CPUExecutionProvider`.

## Dataset Layout & Class Alignment

The benchmark validates dataset label alignment (`alignment_verified=True`) against TorchVision `weights.meta["categories"]` and `data/imagenette_class_index.json` (which maps Imagenette synsets to ImageNet-1k indices `0`, `217`, `482`, `491`, `497`, `566`, `569`, `571`, `574`, and `701`). For full ImageNet-1K validation runs, `--data-dir` must provide either 1,000 category subfolders matching `weights.meta["categories"]` or 1,000 synset subfolders paired with `--class-index-json` covering indices `0` through `999`.

## Reproduce the Benchmark & Diagnostics

Run both architectures, all four precision modes, and profile every session:

```bash
python benchmark.py \
  --data-dir /path/to/imagenet/val \
  --class-index-json /path/to/imagenet_class_index.json \
  --model both --samples 200 --calibration-samples 100 \
  --profile --out-csv results/quantization_audit.csv

```

Run the MobileNetV3-Small graph, `Memcpy`, and prediction audit script (`diagnose_mobilenet_int8.py`) on random or CSV-backed samples (`results/imagenette_alignment_check.csv`):

```bash
python diagnose_mobilenet_int8.py \
  --fp32 models/mobilenet_v3_small_fp32.onnx \
  --int8-static models/mobilenet_v3_small_int8_static.onnx \
  --int8-dyn models/mobilenet_v3_small_int8_dyn.onnx \
  --samples results/imagenette_alignment_check.csv \
  --cuda

```

Regenerate all charts directly from the benchmark CSV:

```bash
python generate_visualizations.py \
  --csv results/quantization_audit.csv --out-dir results

```

This creates:

* `results/precision_size_latency.png` — model footprint, p50, and p95 across precision modes, with zero-based axes.
* `results/corruption_degradation.png` — top-1 accuracy across severity 1–3 for all corruption types, with severity 0 shown separately as a clean baseline.
* `results/pareto_latency_accuracy.png` — clean accuracy versus p50 latency, with model size encoded by color and marker size and Pareto-efficient configurations highlighted.

## Profile Interpretation

With `--profile`, the benchmark enables ONNX Runtime profiling and saves JSON traces per session alongside `results/profiles/provider_operator_summary.csv`. Treat `providers` as the configured provider list rather than proof of where individual nodes executed; inspect trace events and graph/runtime warnings for actual provider execution and added `Memcpy` nodes.

## Benchmark Results (Imagenette, N=200, Batch-1, Quadro T1000)

Evaluated on 200 label-verified Imagenette images (`alignment_verified=True` against `data/imagenette_class_index.json` and torchvision class categories) across clean and 4 synthetic corruptions (`gaussian_noise`, `motion_blur`, `low_light`, `jpeg` at severities 1–3) using `CUDAExecutionProvider,CPUExecutionProvider`.

| Model | Precision | Size (MB) | Clean Top-1 (%) | Mean Corrupted Top-1 (%) | Mean Corrupted Cond Agree (%) | p50 Latency (ms) | p95 Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mobilenet_v3_small` | `fp32` | 9.9855 | 66.0 | 43.79 | 100.00 | 1.2019 | 1.3193 |
| `mobilenet_v3_small` | `fp16` | 5.1406 | 66.0 | 43.92 | 96.58 | 1.4049 | 1.4936 |
| `mobilenet_v3_small` | `int8_dyn` | 2.6816 | 0.0 | 0.04 | 0.21 | 23.0972 | 24.3345 |
| `mobilenet_v3_small` | `int8_static` | 2.7984 | 0.0 | 0.00 | 0.04 | 2.2355 | 2.5513 |
| `resnet18` | `fp32` | 44.6654 | 65.0 | 42.38 | 100.00 | 5.3474 | 5.4797 |
| `resnet18` | `fp16` | 22.3763 | 65.0 | 42.42 | 99.54 | 12.5313 | 12.6212 |
| `resnet18` | `int8_dyn` | 11.2316 | 67.0 | 42.54 | 85.12 | 54.3953 | 58.6750 |
| `resnet18` | `int8_static` | 11.2500 | 67.5 | 43.38 | 77.42 | 6.5995 | 6.7428 |

### Diagnostic Findings, Takeaways & Caveats

* **Strongest quantized trade-off (`resnet18` `int8_static`):** Reaches `67.5%` clean top-1 accuracy (vs. `65.0%` FP32) and `43.38%` mean corrupted top-1 while shrinking model size from `44.6654 MB` to `11.2500 MB` at `6.5995 ms` p50 (vs. `54.3953 ms` p50 for `int8_dyn`).
* **Root cause of `mobilenet_v3_small` INT8 `0.0%` top-1:** Label alignment is verified (`fp32` achieves `65.0%` top-1 on the `N=20` `results/imagenette_alignment_check.csv` check), ruling out a `0..9` vs. `0..999` index bug. Instead, graph inspection shows `mobilenet_v3_small_int8_static.onnx` (`430` nodes) retains `52` `Conv` and `2` `Gemm` nodes wrapped with `107` `QuantizeLinear` and `215` `DequantizeLinear` nodes (`54` added `Memcpy` nodes on CUDA), while `mobilenet_v3_small_int8_dyn.onnx` (`444` nodes) introduces `52` `ConvInteger`, `2` `MatMulInteger`, `54` `DynamicQuantizeLinear`, and `54` `Cast` nodes with `161` added `Memcpy` nodes on CUDA. Both INT8 builds shift top predictions off valid Imagenette classes onto non-target ImageNet-1k classes such as `905` and `904`.
* **Static vs. dynamic INT8 latency:** Static INT8 avoids per-input dynamic quantization overhead and runs much faster than dynamic INT8 on both models (`2.2355 ms` vs. `23.0972 ms` p50 on `mobilenet_v3_small`; `6.5995 ms` vs. `54.3953 ms` p50 on `resnet18`).
* **FP16 size vs. latency:** `fp16` cuts model size by roughly half on both models (`5.1406 MB` on `mobilenet_v3_small`; `22.3763 MB` on `resnet18`), but `resnet18` `fp16` latency rises to `12.5313 ms` p50 vs. `5.3474 ms` for `fp32` on this setup.
* **Severity of motion blur:** `motion_blur` at severity 3 causes the steepest degradation (`2.0%` on `mobilenet_v3_small` FP32; `1.0%` on `resnet18` FP32).
* **Scope & hardware limits:** Results are measured on `N=200` batch-1 inputs on a Quadro T1000 (`N=20` on the alignment diagnostic check); synthetic corruptions do not replace real-world camera validation.
