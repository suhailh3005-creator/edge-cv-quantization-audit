# Edge CV Quantization Audit

## TL;DR — Key Takeaways

- **ResNet18 Static INT8 worked on this subset:** 67.5% top-1, 74.8% smaller than FP32, and 6.59 ms p50 versus 5.50 ms for FP32.
- **MobileNetV3-Small INT8 collapsed to 0% top-1.** Ablations trace the accuracy failure path to Conv quantization: Conv-only gives 0%, while Gemm-only gives 65% top-1 and 100% FP32 agreement. CPU fallback appears in the traces, but provider choice was not the cause of the accuracy collapse.
- **These are development measurements:** evaluation used 200 Imagenette-160 validation images across 10 classes, with 100 training images for calibration. Full train/validation path and SHA-256 checks passed, but the validation split was used in earlier exploration and is not an untouched final holdout.

## Audit Status

| Area | Status |
| --- | --- |
| Data and labels | Calibration and evaluation use separate directories. All 9,469 train and 3,925 validation images passed path/hash isolation. Ten synsets were aligned to ImageNet category indices. |
| Measurements | All 8 model/precision configurations ran on the same 200-image evaluation selection. The CSV has 104 rows for clean data and four corruption types at severities 1–3. Ten automated tests pass. |
| Remaining limits | The validation split is previously exposed; this is not a 1,000-class benchmark. The exact nonlinear mechanism behind MobileNet’s early Conv sensitivity remains open. GPU conditions were not isolated or logged continuously. |

## Verified Measurements

Top-1/top-5 use the same class-balanced 200-image evaluation manifest for every configuration. Size reduction is relative to the same model’s FP32 ONNX file. Latencies include ONNX Runtime input/output handling; preprocessing and model loading are excluded. Each configuration used 15 warmups and 3 repeats of 100 timed calls. The CSV contains pooled latency summaries and the p50, p95, and mean for each repeat. Latencies varied across separate full runs, especially for dynamic INT8, so treat these as measurements from this run rather than a stable device baseline.

**Hardware & Run Metadata:** NVIDIA Quadro T1000 · Driver 615.78.08 · ONNX Runtime 1.32.0 · Imagenette-160 · evaluation N=200 (`val`) · calibration N=100 (`train`) · batch 1.

| Model | Precision | Size (MB) | Reduction | Top-1 (%) | Top-5 (%) | p50 (ms) | p95 (ms) | Throughput (img/s) | Configured providers | CUDA Memcpy trace events |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| MobileNetV3-Small | FP32 | 9.9855 | 0.0% | 66.0 | 85.5 | 1.1240 | 1.2308 | 880.009 | CUDA, CPU | 0 |
| MobileNetV3-Small | FP16 | 5.1406 | 48.5% | 66.0 | 86.0 | 1.3177 | 1.5133 | 748.599 | CUDA, CPU | 0 |
| MobileNetV3-Small | Dynamic INT8 | 2.6816 | 73.1% | 0.0 | 0.0 | 23.1085 | 26.5573 | 41.432 | CUDA, CPU | 161 |
| MobileNetV3-Small | Static INT8 | 2.7984 | 72.0% | 0.0 | 0.0 | 2.1309 | 2.4970 | 452.846 | CUDA, CPU | 54 |
| ResNet18 | FP32 | 44.6654 | 0.0% | 65.0 | 88.5 | 5.5010 | 5.5938 | 182.013 | CUDA, CPU | 0 |
| ResNet18 | FP16 | 22.3763 | 49.9% | 65.0 | 88.5 | 12.5279 | 12.6407 | 79.758 | CUDA, CPU | 0 |
| ResNet18 | Dynamic INT8 | 11.2316 | 74.9% | 67.0 | 90.0 | 93.1075 | 99.0850 | 10.597 | CUDA, CPU | 56 |
| ResNet18 | Static INT8 | 11.2500 | 74.8% | 67.5 | 90.5 | 6.5913 | 6.7841 | 151.527 | CUDA, CPU | 21 |

The providers column is the configured provider list. Traces confirm CPU fallback in the quantized graphs. Memcpy counts are events in one separate profiled inference per configuration; they do not report transfer bytes or transfer duration.

## MobileNet INT8 Diagnosis

On 20 identical preprocessed images, FP32-to-INT8 output cosine similarity was 0.0618 for dynamic INT8 and 0.1562 for static INT8; both had 0% top-1 agreement. Outputs were finite and shaped `[20,1000]`.

The controlled CPU-only ablations locate the failure path in convolution quantization. Dynamic Gemm-only retained 65% top-1 and 100% FP32 agreement; Conv-only produced 0% top-1 and 0% agreement. Quantizing either of the first two Conv nodes alone reduced agreement to 5%. Per-channel weights, reduced range, symmetric activation, and QDQ/QOperator changes did not repair the collapse. Layerwise comparison first exceeded relative L2 error 0.5 at `node_Conv_509` (Conv 5): relative L2 1.105, cosine 0.446. Early Conv quantization sensitivity is confirmed; its exact interaction with downstream nonlinear blocks remains unresolved.

## Visualizations

All charts regenerate from `results/quantization_audit.csv` using pandas:

- `results/precision_size_latency.png` — footprint, p50, and p95 by precision.
- `results/corruption_degradation.png` — top-1 across corruption severities 1–3, with clean baselines shown separately.
- `results/pareto_latency_accuracy.png` — clean top-1 versus p50, with model size encoded visually.

## Reproduce

From the project root, with `data/imagenette2-160/{train,val}` extracted:

```bash
.venv/bin/python benchmark.py \
  --data-dir data/imagenette2-160/val \
  --calibration-data-dir data/imagenette2-160/train \
  --class-index-json data/imagenette_class_index.json \
  --model both --samples 200 --calibration-samples 100 \
  --timing-repeats 3 --profile \
  --out-csv results/quantization_audit.csv

.venv/bin/python diagnose_mobilenet_int8.py \
  --model both --samples 20 --cross-provider \
  --out-json results/numerical_diagnostics.json

.venv/bin/python diagnose_quantization_variants.py
.venv/bin/python diagnose_mobilenet_layers.py
.venv/bin/python generate_visualizations.py \
  --csv results/quantization_audit.csv --out-dir results
.venv/bin/python -m unittest discover -s tests -v
```

The benchmark requires distinct calibration and evaluation directories. It hashes both complete directory trees and rejects path or SHA-256 overlap before calibration/evaluation. It writes manifests to `results/manifests/`: calibration entries contain paths and hashes without labels; evaluation entries contain paths, hashes, and target indices. It uses each model’s pretrained weights transform and makes the resulting NCHW tensor contiguous. Profiling runs in a separate session for one isolated inference per configuration, keeping trace overhead out of the timed calls.

## Artifacts

- `results/quantization_audit.csv` — full 104-row benchmark output, including per-repeat timing summaries.
- `results/profiles/*.json`, `results/profiles/provider_operator_summary.csv` — ONNX Runtime traces and operator/provider summaries.
- `results/manifests/` — split-isolated sample manifests and SHA-256 hashes.
- `results/numerical_diagnostics.json`, `results/quantization_variant_diagnostics.json`, `results/mobilenet_layerwise_diagnostics.json` — numerical comparisons, controlled quantization ablations, and intermediate-layer results.
- `diagnose_quantization_variants.py`, `diagnose_mobilenet_layers.py` — diagnostic scripts.
- `AUDIT_REPORT.md`, `REPRODUCIBILITY.md` — audit findings and reproduction details.
