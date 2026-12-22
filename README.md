# Edge CV Quantization Audit

This repository measures pretrained MobileNetV3-Small and ResNet18 in FP32, FP16, dynamic INT8, and static INT8 with ONNX Runtime. Measurements below are from the **split-isolated N=200 Imagenette-160 development run** in `results/quantization_audit.csv`, performed on a Quadro T1000. They are reproducible development evidence, not ImageNet-1K accuracy or an untouched final test result.

## Audit Progress

| Completed | Remaining / limitation |
| --- | --- |
| Separate calibration from evaluation: static INT8 calibration uses 100 images from Imagenette `train`; evaluation uses 200 images from `val`. Final rerun checks resolved paths and SHA-256 across all 9,469 training and 3,925 validation images, then writes manifests for the selected samples. | Imagenette’s official validation split has already been used in earlier exploratory runs. It is therefore not an untouched final holdout. The current results are development results only. |
| Verified 10 synset folders against `ResNet18_Weights.DEFAULT.meta["categories"]`; labels map to ImageNet indices 0, 217, 482, 491, 497, 566, 569, 571, 574, and 701. All models use their TorchVision weights inference transforms. | The subset covers 10 ImageNet classes. These accuracy values do not estimate full ImageNet-1K performance. |
| Ran all 8 model/precision configurations on the same 200 evaluation images, all 13 clean/corruption conditions, 15 warmups, and 3 × 100 timed batch-1 calls per configuration. Saved one-inference ORT traces. | MobileNet INT8’s numerical failure remains unexplained at operator/layer level. No final holdout or full 1,000-class evaluation has been run. |
| Re-ran exact-input numerical comparison and a controlled MobileNet quantization sweep. Quantizing Conv operators reproduces the collapse; Gemm-only stays aligned. CPU/GPU provider choice is not the cause. | Exact numerical mechanism inside the MobileNet nonlinear blocks remains open; expanded GPU synchronization/integration test coverage remains outstanding. |
| Added a preprocessing assertion and caught non-contiguous TorchVision output. The benchmark and diagnostic now explicitly make transformed NCHW tensors contiguous; all 10 unit tests pass. | The exact interaction between early Conv quantization and downstream nonlinear blocks remains open. |
| Reran the complete matrix with contiguous inputs: 104 rows, 8 configurations, fresh profiles, refreshed numerical diagnostics and all three CSV-driven charts. | Environment/thermal state varies during the run; repeated measurements are reported, but this is not a controlled multi-session thermal study. |
| Reviewed all three rendered charts. The corruption legend is separated from the title and the Pareto chart uses readable short model labels. | A truly untouched final holdout and full ImageNet-1K evaluation remain unavailable. |

## Verified measurements

Clean top-1 and top-5 use the same 200 class-balanced Imagenette validation images for every configuration. Latencies are batch-1 `session.run` times, including ONNX Runtime’s input/output handling; preprocessing is outside the timed region. `p50` and `p95` aggregate 300 calls (3 repeats × 100) after 15 warmups; `repeat_p50_ms`, `repeat_p95_ms`, and `repeat_mean_ms` in the CSV preserve each repeat. Values varied substantially across repeated full-matrix executions (most sharply for dynamic INT8); the hardware was not isolated, so latency should be treated as a measurement of this run rather than a stable device baseline. Size reduction is relative to that architecture’s FP32 ONNX file.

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

The CSV contains the full 104 measured rows, including all four corruption types at severity 1–3, top-1/top-5 counts, agreement values, and timing settings. The PNGs are generated directly from that CSV:

- `results/precision_size_latency.png`
- `results/corruption_degradation.png`
- `results/pareto_latency_accuracy.png`

### Interpretation and caveats

- ResNet18 static INT8 is about 74.8% smaller than FP32, with 67.5% top-1 on this 10-class subset; its p50 is 6.59 ms versus 5.50 ms for FP32. Dynamic INT8 is both much slower and only slightly smaller than static INT8 here.
- FP16 halves model size approximately, but was slower than FP32 for both models on this runtime/GPU. Static INT8 was faster than dynamic INT8 for both architectures.
- MobileNet INT8 scores 0% top-1 and top-5 despite correct label alignment. On 20 identical preprocessed inputs, its FP32-to-INT8 mean cosine similarity was 0.0618 (dynamic) and 0.1562 (static), with 0% top-1 agreement. Outputs were finite and had the expected `[20,1000]` shape. CPU-only and CUDA+CPU dynamic-INT8 top-1 predictions agreed 100%; static agreed 95%. Provider choice alone therefore does not account for the collapse. The exact root cause is not established.
- Controlled CPU-only variants identify convolution quantization as the failure path: dynamic Gemm-only preserved 65% top-1 and 100% FP32 agreement, while Conv-only produced 0%/0%. Per-channel weights, reduced range, or symmetric activation did not repair either of the first two Conv nodes. Static QDQ quantizing either first Conv alone also reduced top-1/agreement to 5%; full static QDQ per-channel and QOperator stayed at 0%. Signed QDQ activations improved cosine similarity to 0.375 but remained at 0% top-1. Layerwise output checks first exceed relative L2 error 0.5 at `node_Conv_509` (graph-order Conv 5, cosine 0.446, relative L2 1.105). This locates the sensitive path in early Conv layers and their downstream nonlinear propagation; the precise numerical mechanism is still unproven. See `results/quantization_variant_diagnostics.json` and `results/mobilenet_layerwise_diagnostics.json`.
- Traces show actual CPU fallback for quantized graphs. MobileNet dynamic INT8 had 108 CPU node events, 445 CUDA node events, and 161 CUDA `Memcpy` node events; static had 54 CPU, 447 CUDA, and 54 `Memcpy`. ResNet dynamic had 39 CPU, 168 CUDA, and 56 `Memcpy`; static had 21 CPU, 148 CUDA, and 21 `Memcpy`. Counts describe one profiled inference’s trace events, not bytes transferred or transfer time. FP32 and FP16 node events in these traces were assigned to CUDA.
- The device was a Quadro T1000 (driver 615.78.08). GPU state varied; the post-run spot check recorded 70°C, 0% utilization, 1 MiB reported use, 300 MHz, and 4.56 W. See `results/run_environment.json` and `REPRODUCIBILITY.md` for the timestamped capture and limits.
- The initial run calibrated on the same validation directory as evaluation. Its provenance is retained in Git history, but its results are not current evidence. The current training-calibrated run fixes direct split reuse; it cannot undo prior exposure to validation data for exploratory decisions.

## Reproduce

From the project root, with dependencies installed and `data/imagenette2-160/{train,val}` extracted:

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

.venv/bin/python generate_visualizations.py \
  --csv results/quantization_audit.csv --out-dir results

.venv/bin/python -m unittest discover -s tests -v
```

The benchmark requires separate calibration and evaluation directories. It writes path/hash manifests to `results/manifests/`, applies each architecture’s TorchVision weights transform, exports ONNX models, calibrates static INT8 with training images only and no labels, and creates a separate profiled session for one trace inference so profiling does not affect timed latency. `--cpu-only` selects CPUExecutionProvider explicitly. Providers in the CSV are the session’s configured providers; inspect the trace JSON to establish node assignments.

## Files

- `results/quantization_audit.csv` — full machine-readable run output.
- `results/profiles/*.json` and `results/profiles/provider_operator_summary.csv` — ONNX Runtime traces and provider/operator summary.
- `results/manifests/` — evaluation labels and label-free calibration paths with SHA-256 hashes.
- `results/numerical_diagnostics.json` — exact-input numerical checks.
- `results/quantization_variant_diagnostics.json` and `results/mobilenet_layerwise_diagnostics.json` — controlled Conv/Gemm and intermediate activation diagnostics.
- `diagnose_quantization_variants.py` and `diagnose_mobilenet_layers.py` — scripts to reproduce those CPU-only diagnostics.
- `AUDIT_REPORT.md` — findings, corrections, and unresolved issues.
- `REPRODUCIBILITY.md` — environment and execution details.
