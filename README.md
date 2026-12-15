# Edge CV Quantization Audit

This repository benchmarks ImageNet-1K pretrained MobileNetV3-Small and ResNet18 ONNX models in FP32, FP16, dynamic INT8, and static INT8. It records clean and corrupted top-1 accuracy, prediction agreement, model size, batch-1 latency, and ONNX Runtime operator-provider assignments.

## Measurement status

The workspace used for this update contains CIFAR-10 only. It does not contain an ImageNet-1K validation directory, so no ImageNet-aligned accuracy matrix, provider trace, or charts can be produced from the available data. The existing `quantization_audit.csv` and `quantization_audit_2.csv` are earlier CIFAR-10 smoke outputs and must not be presented as ImageNet-1K results. The benchmark now validates the class-folder mapping and stops before measuring if it cannot prove alignment.

Do not publish a completed trade-off table until the command below has finished with the authorized ImageNet validation data. No measured ImageNet values are hardcoded in the plotting script or documentation.

## Dataset layout and class alignment

Provide the ImageNet validation images in one of these layouts:

1. `--data-dir` contains exactly 1,000 subfolders named exactly as the selected TorchVision weights' `weights.meta["categories"]` entries.
2. `--data-dir` contains exactly 1,000 synset subfolders (for example `n01440764`). Also provide an official index-to-synset-and-category JSON file with `--class-index-json`. It must cover indices `0` through `999`; each category label is checked against the weights' category at that index, and the folder set must match the synset set.

For the second layout, each JSON entry has the form `"0": ["n01440764", "tench"]`. The benchmark rejects incomplete mappings, category mismatches, duplicate synsets, missing/extra folders, and empty class folders. It uses class-balanced deterministic sampling, then reports the verified mapping description with each CSV row. Use the validation set only; do not substitute CIFAR-10 labels for ImageNet classes.

## Reproduce the benchmark

Install dependencies in an isolated environment. The ONNX Runtime GPU build must match the host's CUDA driver/runtime; `--cpu-only` forces CPU execution.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run both architectures, all four precision modes, and profile every session:

```bash
python benchmark.py \
  --data-dir /path/to/imagenet/val \
  --class-index-json /path/to/imagenet_class_index.json \
  --model both --samples 200 --calibration-samples 100 \
  --profile --out-csv results/quantization_audit.csv
```

Omit `--class-index-json` only when the folder names are the exact category strings in the weights metadata. The default benchmark has batch size 1, 15 warmups, and 100 timed inferences. Static INT8 calibration uses the deterministic, class-balanced sample and does not read its labels. Set a larger `--samples` value for a more stable accuracy estimate. The script exports ONNX models to `models/`, profile JSON traces and a provider/operator summary to `results/profiles/`, and the complete measurement matrix to the CSV.

Regenerate all charts directly from the CSV with pandas:

```bash
python generate_visualizations.py \
  --csv results/quantization_audit.csv --out-dir results
```

This creates:

- `results/precision_size_latency.png` — model footprint, p50, and p95 across precision modes, with zero-based axes.
- `results/corruption_degradation.png` — ImageNet top-1 accuracy across severity 1–3 for all corruption types, with severity 0 shown separately as a clean baseline.
- `results/pareto_latency_accuracy.png` — clean accuracy versus p50 latency, with model size encoded by color and marker size and Pareto-efficient configurations highlighted.

Each chart includes the models, sample count, batch size, and hardware recorded by the run. The visualizer rejects CSVs without all requested precision modes or a verified class-alignment flag; it reads all plotted values from the CSV.

## Profile interpretation

With `--profile`, the benchmark enables ONNX Runtime profiling and saves the returned JSON trace for each model/precision session. `results/profiles/provider_operator_summary.csv` is extracted from trace node events using their `provider` and `op_name` fields. Report operator placement only from these trace events. The CSV's `providers` field is the session's configured provider list and is not evidence that a node ran on that provider.

## Result fields and limits

Each CSV row records model, sample count, batch size, model size in MB (including external ONNX weights), precision, corruption, severity, top-1 accuracy, agreement with FP32 clean and condition-specific predictions, p50/p95/mean latency, configured providers, profile path, hardware, and alignment verification. Agreement percentages are prediction agreement, not accuracy. Latency is measured after warmup for a single input; performance depends on the selected execution provider and hardware.

The script uses pretrained ImageNet-1K weights and checks dataset folder/index alignment against `weights.meta["categories"]` before calculating `top1_acc`. Accuracy is meaningful only for an aligned labeled ImageNet evaluation set. Corruption measurements are synthetic and should not be generalized to real camera failure modes without separate validation.
