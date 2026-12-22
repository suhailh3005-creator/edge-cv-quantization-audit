# Experimental Integrity Audit Report

## Scope and disposition

The audit reviewed `benchmark.py`, `diagnose_mobilenet_int8.py`, `diagnose_quantization_variants.py`, `diagnose_mobilenet_layers.py`, `prepare_imagenette.py`, `generate_visualizations.py`, project documentation, result CSVs, ONNX traces, and the test suite. The corrected N=200 run was executed on 2026-12-22 on a Quadro T1000 using Imagenette-160. It is a development benchmark, not a final unbiased holdout result. The failure path is traced to early Conv quantization, while the exact nonlinear propagation mechanism and a never-exposed holdout remain unresolved.

## Findings

| Severity | Finding and evidence | Correction / current status |
| --- | --- | --- |
| Critical | Earlier benchmark run selected static calibration images from the same validation directory as evaluation. Path exclusion prevented identical path reuse but did not create an independent source split. | Benchmark now requires distinct calibration and evaluation roots and rejects resolved-path or SHA-256 overlap. Corrected run uses Imagenette train for calibration and val for evaluation. Label-free calibration and labeled evaluation manifests are saved. |
| High | The validation split was previously used in exploratory results and comparison decisions. It cannot now serve as an untouched final holdout. | Current results are explicitly development-only. No claim is made that the current val set is untouched. A genuinely untouched final split remains unavailable. |
| High | MobileNetV3-Small INT8 produced 0% top-1 and top-5 despite verified labels, while FP32 reached 66% top-1. | Reproduced using training-only calibration. Controlled CPU-only quantization isolates the failure to convolution quantization: dynamic Gemm-only retains 65% top-1/100% agreement; Conv-only yields 0%/0%. The first two Conv nodes, quantized individually, each reduce top-1 agreement to 5%. Layerwise full dynamic INT8 first exceeds relative L2 error 0.5 at graph-order Conv 5 (`node_Conv_509`, relL2 1.105, cosine 0.446). CPU-only and CUDA+CPU dynamic predictions agree 100%, ruling out provider selection as the cause. The precise nonlinear/numerical mechanism remains open. |
| High | CUDA provider selection did not imply all graph nodes ran on CUDA. | Inspected trace node events. Quantized graphs had CPU fallback and CUDA `Memcpy` events; actual counts are documented in README and machine-readable traces. |
| Medium | Prior latency findings represented a single timing run and profiling behavior could contaminate timing or hit trace event limits. | Timed 300 calls after 15 warmups across 3 repeats per config; CSV stores per-repeat p50/p95/mean and aggregate values. Each profile is produced by a separate session with a single inference. Input/output handling in `session.run` remains included; preprocessing and model loading are excluded. |
| Medium | No broad automated checks existed for split integrity, class alignment, labels, preprocessing layout, and top-k calculation. | Added 9 `unittest` cases for same-path/hash overlap, disjoint split, mapping errors, deterministic selection, label range/shape, top-1/top-5, non-finite logits, and contiguous deterministic pretrained transforms. |
| Medium | Dataset has only 10 ImageNet classes, so reported accuracy could be mistaken for ImageNet-1K accuracy. | Synset-to-index alignment is verified against weights metadata; README labels all results as 10-class Imagenette development results. |
| Low | FP16 and quantized speed results are hardware/runtime dependent and unusual overhead is material. | Reported measured latency, repeat configuration, providers, and model sizes without generalizing beyond this environment. FP16 ResNet18 and both dynamic INT8 configurations are slower than FP32 here. |

## Verified data and label handling

- Dataset source: Imagenette-160 train and validation folders. Both use synset directory names.
- Mapping JSON was generated from `torchvision.models.ResNet18_Weights.DEFAULT.meta["categories"]` and verified for the ten Imagenette synsets. The selected target indices are `0, 217, 482, 491, 497, 566, 569, 571, 574, 701`.
- Both architecture evaluators use their own `weights.transforms()` transform. Images are opened and converted to RGB. The model inputs are contiguous float32 NCHW tensors with shape `[1,3,224,224]`.
- The same deterministic 200-image evaluation selection is used for each precision of each architecture. Calibration reads images only and does not consume labels.
- Before the final rerun, all 9,469 training images and 3,925 validation images passed resolved-path and SHA-256 cross-split disjointness checks. The benchmark performs this full-directory check before export, calibration, or evaluation. `results/manifests/*_evaluation.csv` contains path, SHA-256, and target index for 200 selected rows. `*_calibration.csv` contains path and SHA-256, with no target labels, for 100 selected training rows.

## Quantization and model behavior

ONNX export uses opset 18. FP16 conversion preserves float input/output types. Dynamic INT8 uses ONNX Runtime `quantize_dynamic` with QInt8 weights. Static INT8 uses ONNX Runtime QDQ with QInt8 weights, QUInt8 activations, and a reader over 100 training images. Calibration is deterministic with seed 43, and no evaluation image is included by path or content hash.

MobileNet’s quantized graph has expected float input/output shape and finite outputs, but logits are substantially different from FP32. Controlled variants show the failure follows Conv quantization rather than Gemm quantization or provider selection. Quantizing only Gemm yields exact FP32 logits on the diagnostic inputs. Quantizing Conv operators alone reproduces the failure. Per-channel weights, reduced range, and symmetric activation options do not fix the first two Conv nodes. Static QDQ quantizing either of the first two Conv nodes alone also reduces agreement to 5%; full static QDQ per-channel and QOperator variants remain at 0% top-1. Layerwise checks show moderate initial output differences (stem relL2 0.067, second Conv 0.397), then a larger jump at the fifth Conv node `node_Conv_509` (relL2 1.105, cosine 0.446). This is evidence for an early convolution quantization sensitivity compounded downstream, but does not yet explain the exact numerical mechanism or isolate the downstream activation interaction.

ResNet18 INT8 outputs are much closer to FP32 on the 20-input diagnostic: dynamic cosine 0.9959 and 100% top-1 agreement; static cosine 0.9952 and 90% top-1 agreement. Small diagnostic subset accuracy is not comparable to the 200-image table.

## Runtime and profiling findings

Configured providers were CUDAExecutionProvider and CPUExecutionProvider. Trace node assignment for a single profiled inference:

| Model | Precision | CPU node events | CUDA node events | CUDA Memcpy events |
| --- | --- | ---: | ---: | ---: |
| MobileNetV3-Small | FP32 | 0 | 122 | 0 |
| MobileNetV3-Small | FP16 | 0 | 124 | 0 |
| MobileNetV3-Small | Dynamic INT8 | 108 | 445 | 161 |
| MobileNetV3-Small | Static INT8 | 54 | 447 | 54 |
| ResNet18 | FP32 | 0 | 49 | 0 |
| ResNet18 | FP16 | 0 | 51 | 0 |
| ResNet18 | Dynamic INT8 | 39 | 168 | 56 |
| ResNet18 | Static INT8 | 21 | 148 | 21 |

These are trace event counts, not graph bytes or measured transfer duration. CPU assignments include quantized operators and dequantization paths. The trace and `provider_operator_summary.csv` are the evidence; provider configuration by itself is not used to infer execution.

## Tests performed

Executed:

```text
.venv/bin/python -m py_compile benchmark.py diagnose_mobilenet_int8.py generate_visualizations.py
.venv/bin/python -m unittest discover -s tests -v
```

Result: syntax compilation passed; 10 tests passed after explicitly making transformed inputs contiguous and adding latency repeat aggregation checks. An earlier run of the new preprocessing test failed because TorchVision’s transform output was not contiguous; that finding led to the code correction and a full 104-row matrix rerun. This suite is not the comprehensive suite specified in the original audit request. In particular, it does not establish GPU synchronization correctness or exercise every model/precision end-to-end under test assertions. The full benchmark itself did execute all 8 configurations.

## Remaining issues

1. MobileNet INT8’s failure path is confirmed to be convolution quantization, with early Conv nodes highly sensitive. Further tests must isolate the interaction with downstream HardSwish and squeeze-excitation operations before claiming the precise numerical root cause.
2. No untouched final holdout is present. Imagenette validation has prior exploratory exposure, and the 10-class subset is not a substitute for ImageNet-1K.
3. Automated coverage for preprocessing values, quantized parameter ranges, profile parsing, GPU timing synchronization, and failure/provider availability needs extension.
4. GPU utilization, clocks, and temperature were not sampled continuously or controlled. Repeated measurements improve visibility but do not establish thermal or process-isolation control.
5. No multi-run confidence interval or separate-day latency repeat was collected.
