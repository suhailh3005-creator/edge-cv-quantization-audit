# Reproducibility Record

## Run identity

- Date: 2026-12-22 (system local time in environment: Asia/Kolkata)
- Dataset: Imagenette-160, `train` used only for activation calibration and `val` for development evaluation
- Evaluation: 200 images, class-balanced across the ten mapped synsets; seed 42
- Calibration: 100 images, seed 43; no labels read by calibration reader
- Batch size: 1
- Warmup: 15 calls per configuration
- Timing: 3 repeats × 100 calls per configuration; preprocessing excluded, `InferenceSession.run` input/output handling included
- Profile: separate session, one inference per profile
- Models: TorchVision default pretrained MobileNetV3-Small and ResNet18 weights
- Quantization: dynamic QInt8; static QDQ QInt8 weights and QUInt8 activations

## Environment observed

- OS/platform: Linux x86_64, Python 3.12.15
- PyTorch: 2.15.0+cu132
- TorchVision: 0.29.2+cu132
- ONNX Runtime: 1.32.0
- ONNX Runtime available providers: TensorRT, CUDA, CPU
- Configured for benchmark: CUDAExecutionProvider, CPUExecutionProvider
- GPU: NVIDIA Quadro T1000
- NVIDIA driver: 615.78.08
- CUDA runtime used by PyTorch: 13.2
- `results/run_environment.json` records a post-run spot check: 70°C, 0% utilization, 1 MiB reported use, 300 MHz graphics clock, and 4.56 W. These are a point-in-time sample, not full-run telemetry. The CUDA/cuDNN shared library versions and continuous thermal history were not captured.

## Dataset and integrity

Imagenette-160 archive was obtained from the fast.ai image classification dataset distribution (`imagenette2-160.tgz`). The mapping `data/imagenette_class_index.json` maps folder synsets to ImageNet class indices and category strings from ResNet18 weights metadata. The full dataset and exported ONNX files are local ignored artifacts; CSV manifests under `results/manifests/` record selected absolute image paths and SHA-256 values.

The final matrix rerun checked all 9,469 training and 3,925 validation image paths and SHA-256 hashes before model export, calibration, or evaluation. The selected manifests contain 100 calibration paths/hashes and 200 evaluation paths/hashes/labels, with no cross-role duplicate. The evaluation split had been accessed in previous exploratory runs, so it is not an untouched holdout and these measurements must remain labeled development results. Pretrained ImageNet weights may also have seen overlapping source images; no training-set provenance audit of the weights was performed.

## Commands executed

```bash
.venv/bin/python -u benchmark.py \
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

.venv/bin/python -m py_compile benchmark.py diagnose_mobilenet_int8.py generate_visualizations.py
.venv/bin/python -m unittest discover -s tests -v
```

## Reproduction notes

Benchmark output overwrites the requested CSV unless `--append` is supplied. The default sample seed is 42. The class-index JSON and dataset root must match the synset folders. `results/quantization_audit.csv` has 104 rows: 8 model/precision combinations × 13 clean/corruption conditions. Charts read this CSV through pandas and can be regenerated without editing measurements.

The benchmark uses each pretrained weight enum’s inference transform and explicitly makes tensors contiguous. It exports opset-18 ONNX models. Static calibration uses a training split, no labels, and a separate calibration reader. The full training and validation roots are hashed for cross-split overlap before the sampled calibration/evaluation run. Inference session provider assignments must be read from ORT trace JSON; the provider list in the result CSV only describes configured/active session providers. Per-repeat latency p50/p95/mean arrays are stored as JSON strings in the result CSV.

## Evidence files

- `results/quantization_audit.csv`
- `results/manifests/`
- `results/profiles/*.json`
- `results/profiles/provider_operator_summary.csv`
- `results/numerical_diagnostics.json`
- `results/quantization_variant_diagnostics.json`
- `results/mobilenet_layerwise_diagnostics.json`
- `results/run_environment.json`
- `results/precision_size_latency.png`
- `results/corruption_degradation.png`
- `results/pareto_latency_accuracy.png`
