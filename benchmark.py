"""ImageNet-aligned ONNX quantization and corruption benchmark."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torchvision import models, transforms


PRECISIONS = ("fp32", "fp16", "int8_dyn", "int8_static")
CORRUPTIONS = (
    ("clean", 0),
    *((kind, severity) for kind in ("gaussian_noise", "motion_blur", "low_light", "jpeg")
      for severity in (1, 2, 3)),
)
CSV_FIELDS = (
    "model", "sample_count", "batch_size", "model_size_mb", "precision",
    "corruption", "severity", "top1_correct", "top1_acc", "top5_correct", "top5_acc",
    "accuracy_delta_vs_fp32_pp", "fp32_clean_agree", "fp32_cond_agree",
    "p50_ms", "p95_ms", "mean_ms", "throughput_img_s", "timing_repeats",
    "repeat_p50_ms", "repeat_p95_ms", "repeat_mean_ms",
    "warmup_runs", "timed_runs_per_repeat", "providers", "profile_path",
    "hardware", "alignment_verified", "alignment_description",
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_model_and_weights(model_name):
    if model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
    elif model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    model.eval()
    return model, weights


def make_preprocess(weights):
    transform = weights.transforms()
    return lambda image: transform(image).contiguous()


def normalize_label(label):
    return " ".join(label.casefold().replace("_", " ").split())


def read_synset_index(path, categories):
    """Read index -> [synset, label] metadata and verify labels against weights."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = {}
    if isinstance(raw, list):
        iterator = enumerate(raw)
    elif isinstance(raw, dict):
        iterator = raw.items()
    else:
        raise ValueError("class-index JSON must be a list or an index-keyed object")

    for raw_index, value in iterator:
        try:
            index = int(raw_index)
        except (TypeError, ValueError) as exc:
            raise ValueError("class-index JSON keys must be zero-based class indices") from exc
        if index < 0 or index >= len(categories):
            raise ValueError(f"Class index {index} is outside the model output range")
        if isinstance(value, dict):
            synset, label = value.get("synset"), value.get("label") or value.get("name")
        elif isinstance(value, (tuple, list)) and len(value) >= 2:
            synset, label = value[0], value[1]
        else:
            raise ValueError(f"Class-index entry {raw_index!r} must contain synset and label")
        if not isinstance(synset, str) or not isinstance(label, str):
            raise ValueError(f"Invalid synset/label in class-index entry {raw_index!r}")
        if index in entries:
            raise ValueError(f"Duplicate class index {index} in class-index JSON")
        aliases = {normalize_label(alias) for alias in categories[index].split(",")}
        if normalize_label(label) not in aliases and normalize_label(label) != normalize_label(categories[index]):
            raise ValueError(
                f"Class-index mismatch at {index}: {label!r} is not an alias of "
                f"weights.meta['categories'][{index}]={categories[index]!r}"
            )
        entries[index] = (synset, label)

    if not entries:
        raise ValueError("Class-index JSON contains no classes")
    synset_to_idx = {synset: index for index, (synset, _) in entries.items()}
    if len(synset_to_idx) != len(entries):
        raise ValueError("Class-index JSON contains duplicate synset IDs")
    return synset_to_idx


def image_paths(directory):
    return sorted(path for path in directory.rglob("*")
                  if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_split_isolation(evaluation_paths, calibration_paths):
    evaluation = {Path(path).resolve() for path in evaluation_paths}
    calibration = {Path(path).resolve() for path in calibration_paths}
    path_overlap = evaluation & calibration
    evaluation_hashes = {sha256(path) for path in evaluation}
    calibration_hashes = {sha256(path) for path in calibration}
    hash_overlap = evaluation_hashes & calibration_hashes
    if path_overlap or hash_overlap:
        raise ValueError(f"Split overlap: paths={len(path_overlap)}, duplicate SHA-256={len(hash_overlap)}")
    return evaluation_hashes, calibration_hashes


def validate_labels(labels, sample_count, num_classes):
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != sample_count:
        raise ValueError(f"Expected {sample_count} one-dimensional labels; got {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Labels must be integer class indices")
    if len(labels) == 0 or int(labels.min()) < 0 or int(labels.max()) >= num_classes:
        raise ValueError(f"Labels must be in [0, {num_classes - 1}]")
    return labels


def classification_counts(logits, labels):
    logits = np.asarray(logits)
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] == 0:
        raise ValueError("Logits must be a non-empty [batch, classes] matrix")
    labels = validate_labels(labels, logits.shape[0], logits.shape[1])
    if not np.isfinite(logits).all():
        raise ValueError("Logits must be a finite [batch, classes] matrix")
    top1 = np.argmax(logits, axis=1)
    top5 = np.argpartition(logits, -min(5, logits.shape[1]), axis=1)[:, -min(5, logits.shape[1]):]
    return int(np.sum(top1 == labels)), int(np.sum([label in row for label, row in zip(labels, top5)]))


def summarize_latencies(repeats):
    """Summarize timed calls and preserve per-repeat variability (warmups excluded upstream)."""
    repeat_arrays = [np.asarray(values, dtype=np.float64) for values in repeats]
    if not repeat_arrays or any(values.size == 0 or not np.isfinite(values).all()
                                or np.any(values < 0) for values in repeat_arrays):
        raise ValueError("Latency repeats must contain finite nonnegative measurements")
    flat = np.concatenate(repeat_arrays)
    total_seconds = float(flat.sum() / 1000.0)
    return {
        "p50_ms": float(np.percentile(flat, 50)),
        "p95_ms": float(np.percentile(flat, 95)),
        "mean_ms": float(np.mean(flat)),
        "throughput_img_s": float(len(flat) / total_seconds) if total_seconds else float("inf"),
        "repeat_p50_ms": [float(np.percentile(values, 50)) for values in repeat_arrays],
        "repeat_p95_ms": [float(np.percentile(values, 95)) for values in repeat_arrays],
        "repeat_mean_ms": [float(np.mean(values)) for values in repeat_arrays],
    }


def write_manifest(path, rows, include_labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["split", "path", "sha256"] + (["target_index"] if include_labels else [])
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for item in rows:
            file_path, *rest = item
            row = {"split": "evaluation" if include_labels else "calibration",
                   "path": str(Path(file_path).resolve()), "sha256": sha256(file_path)}
            if include_labels:
                row["target_index"] = rest[0]
            writer.writerow(row)


def build_aligned_samples(data_dir, categories, class_index_path, sample_limit, seed,
                          excluded_paths=None, require_nonempty=True):
    """Validate all class folders, then choose a deterministic class-balanced sample."""
    dirs = sorted(path for path in data_dir.iterdir() if path.is_dir())
    if not dirs:
        raise ValueError(f"No class folders found under {data_dir}")
    folder_names = {path.name for path in dirs}

    category_to_idx = {category: index for index, category in enumerate(categories)}
    if folder_names.issubset(category_to_idx):
        folder_to_idx = {category: category_to_idx[category] for category in folder_names}
        alignment = "folder names exactly match weights.meta categories"
    else:
        if class_index_path is None:
            raise ValueError(
                "ImageNet synset folders require --class-index-json with the official "
                "index -> [synset, category-name] mapping"
            )
        synset_to_idx = read_synset_index(class_index_path, categories)
        if folder_names != set(synset_to_idx):
            missing = sorted(set(synset_to_idx) - folder_names)[:5]
            extra = sorted(folder_names - set(synset_to_idx))[:5]
            raise ValueError(
                "Synset folders do not match the validated class-index mapping; "
                f"missing examples={missing}, unexpected examples={extra}"
            )
        folder_to_idx = synset_to_idx
        alignment = f"synset folders verified against {class_index_path} and model categories"

    if len(set(folder_to_idx.values())) != len(folder_to_idx):
        raise ValueError("Dataset folders do not map one-to-one to model output indices")

    per_class = []
    excluded_paths = {Path(path).resolve() for path in (excluded_paths or ())}
    for folder in dirs:
        paths = [path for path in image_paths(folder) if path.resolve() not in excluded_paths]
        if not paths and require_nonempty:
            raise ValueError(f"Class folder contains no supported images: {folder}")
        if paths:
            per_class.append((folder_to_idx[folder.name], paths))
    if not per_class:
        raise ValueError("No images remain after excluding evaluation samples")
    per_class.sort(key=lambda entry: entry[0])

    available_count = sum(len(paths) for _, paths in per_class)
    target_count = min(sample_limit, available_count)
    # Round-robin through classes so the first sample_limit paths are not one class.
    selected = []
    offset = 0
    while len(selected) < target_count:
        added = False
        for label, paths in per_class:
            if offset < len(paths) and len(selected) < target_count:
                selected.append((paths[offset], label))
                added = True
        if not added:
            break
        offset += 1
    rng = np.random.default_rng(seed)
    if target_count < available_count:
        # Keep class-balanced ordering, but select a reproducible starting rotation.
        start = int(rng.integers(0, len(selected)))
        selected = selected[start:] + selected[:start]
    return selected, alignment


class ImageNetCalibrationReader(CalibrationDataReader):
    def __init__(self, paths, input_name, preprocess):
        self.paths = list(paths)
        self.input_name = input_name
        self.preprocess = preprocess
        self.index = 0

    def get_next(self):
        if self.index >= len(self.paths):
            return None
        with Image.open(self.paths[self.index]) as image:
            tensor = self.preprocess(image.convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
        self.index += 1
        return {self.input_name: tensor}

    def rewind(self):
        self.index = 0


def apply_corruption(image, kind, severity, seed, sample_index):
    if kind == "clean":
        return image
    if kind == "gaussian_noise":
        std = (0.04, 0.08, 0.14)[severity - 1]
        array = np.asarray(image, dtype=np.float32) / 255.0
        rng = np.random.default_rng(seed + sample_index * 1009 + severity * 97)
        noisy = np.clip(array + rng.normal(0.0, std, array.shape), 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).astype(np.uint8))
    if kind == "motion_blur":
        return image.filter(ImageFilter.GaussianBlur(radius=(2, 4, 7)[severity - 1]))
    if kind == "low_light":
        return ImageEnhance.Brightness(image).enhance((0.65, 0.42, 0.22)[severity - 1])
    if kind == "jpeg":
        import io

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=(60, 30, 12)[severity - 1])
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")
    raise ValueError(f"Unknown corruption: {kind}")


def export_models(model, model_name, model_dir):
    import onnx

    model_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = model_dir / f"{model_name}_fp32.onnx"
    fp16_path = model_dir / f"{model_name}_fp16.onnx"
    dynamic_path = model_dir / f"{model_name}_int8_dyn.onnx"
    static_path = model_dir / f"{model_name}_int8_static.onnx"
    sample = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, sample, str(fp32_path), input_names=["input"],
                      output_names=["logits"], opset_version=18)
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    from onnxruntime.transformers.float16 import convert_float_to_float16

    fp16_model = convert_float_to_float16(onnx.load(str(fp32_path)), keep_io_types=True)
    onnx.save(fp16_model, str(fp16_path))
    quantize_dynamic(model_input=str(fp32_path), model_output=str(dynamic_path),
                     weight_type=QuantType.QInt8)
    return {"fp32": fp32_path, "fp16": fp16_path,
            "int8_dyn": dynamic_path, "int8_static": static_path}


def model_size_mb(path):
    total = path.stat().st_size
    external_data = Path(f"{path}.data")
    if external_data.exists():
        total += external_data.stat().st_size
    return total / (1024.0 * 1024.0)


def summarize_profile(profile_path, summary_rows, model_name, precision):
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    counts = Counter()
    for event in events:
        args = event.get("args", {})
        provider = args.get("provider")
        op_name = args.get("op_name")
        if provider and op_name:
            counts[(provider, op_name)] += 1
    for (provider, op_name), count in sorted(counts.items()):
        summary_rows.append({"model": model_name, "precision": precision,
                             "provider": provider, "op_name": op_name,
                             "node_event_count": count, "profile_path": str(profile_path)})


def benchmark_session(path, precision, model_name, samples, preprocess, providers,
                      seed, profile_dir, enable_profile, fp32_clean=None, fp32_cond=None,
                      profile_summary_rows=None, hardware="unknown", alignment="",
                      timing_repeats=3, timed_runs=100, warmup_runs=15):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_profiling = False
    session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    input_name = session.get_inputs()[0].name
    tensor = preprocess(samples[0][0]).unsqueeze(0).numpy().astype(np.float32)
    for _ in range(warmup_runs):
        session.run(None, {input_name: tensor})

    latencies = []
    for _ in range(timing_repeats):
        repeat = []
        for _ in range(timed_runs):
            start = time.perf_counter()
            output = session.run(None, {input_name: tensor})[0]
            # session.run returns host NumPy outputs, so the output transfer completes before timing ends.
            repeat.append((time.perf_counter() - start) * 1000.0)
        latencies.append(repeat)
    latency_summary = summarize_latencies(latencies)

    rows = []
    clean_preds = []
    cond_preds = {}
    for kind, severity in CORRUPTIONS:
        predictions = []
        logits_all = []
        clean_agree = 0
        cond_agree = 0
        for index, (image, target) in enumerate(samples):
            corrupted = apply_corruption(image, kind, severity, seed, index)
            x = preprocess(corrupted).unsqueeze(0).numpy().astype(np.float32)
            logits = session.run(None, {input_name: x})[0]
            if logits.shape != (1, 1000) or not np.isfinite(logits).all():
                raise ValueError(f"Invalid logits from {path}: shape={logits.shape}")
            logits_all.append(logits[0])
            pred = int(np.argmax(logits, axis=1)[0])
            predictions.append(pred)
            if fp32_clean is not None:
                clean_agree += pred == fp32_clean[index]
            if fp32_cond is not None:
                cond_agree += pred == fp32_cond[(kind, severity)][index]
        if (kind, severity) == ("clean", 0):
            clean_preds = predictions
        cond_preds[(kind, severity)] = predictions
        count = len(samples)
        labels = np.asarray([target for _, target in samples], dtype=np.int64)
        top1_correct, top5_correct = classification_counts(np.asarray(logits_all), labels)
        fp32_top1 = (int(np.sum(np.asarray(fp32_cond[(kind, severity)]) == labels))
                     if fp32_cond is not None else top1_correct)
        rows.append({
            "model": model_name, "sample_count": count, "batch_size": 1,
            "model_size_mb": round(model_size_mb(path), 4), "precision": precision,
            "corruption": kind, "severity": severity,
            "top1_correct": top1_correct,
            "top1_acc": round(100.0 * top1_correct / count, 2),
            "top5_correct": top5_correct,
            "top5_acc": round(100.0 * top5_correct / count, 2),
            "accuracy_delta_vs_fp32_pp": round(100.0 * (top1_correct - fp32_top1) / count, 2),
            "fp32_clean_agree": round(100.0 * clean_agree / count, 2)
            if fp32_clean is not None else 100.0,
            "fp32_cond_agree": round(100.0 * cond_agree / count, 2)
            if fp32_cond is not None else 100.0,
            "p50_ms": round(latency_summary["p50_ms"], 4),
            "p95_ms": round(latency_summary["p95_ms"], 4),
            "mean_ms": round(latency_summary["mean_ms"], 4),
            "throughput_img_s": round(latency_summary["throughput_img_s"], 3),
            "timing_repeats": timing_repeats,
            "repeat_p50_ms": json.dumps([round(value, 4) for value in latency_summary["repeat_p50_ms"]]),
            "repeat_p95_ms": json.dumps([round(value, 4) for value in latency_summary["repeat_p95_ms"]]),
            "repeat_mean_ms": json.dumps([round(value, 4) for value in latency_summary["repeat_mean_ms"]]),
            "warmup_runs": warmup_runs,
            "timed_runs_per_repeat": timed_runs,
            "providers": ",".join(session.get_providers()),
            "profile_path": "",
            "hardware": hardware,
            "alignment_verified": True,
            "alignment_description": alignment,
        })

    profile_path = None
    if enable_profile:
        profile_dir.mkdir(parents=True, exist_ok=True)
        profile_options = ort.SessionOptions()
        profile_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        profile_options.enable_profiling = True
        profile_options.profile_file_prefix = str(
            (profile_dir / f"{model_name}_{precision}").resolve()
        )
        profile_session = ort.InferenceSession(
            str(path), sess_options=profile_options, providers=providers
        )
        # A single profiled inference records graph node/provider assignments; keeping this
        # separate avoids trace event caps and excludes profiling overhead from latency.
        profile_input = profile_session.get_inputs()[0].name
        profile_session.run(None, {profile_input: tensor})
        generated = Path(profile_session.end_profiling())
        destination = profile_dir / f"{model_name}_{precision}.json"
        if generated.resolve() != destination.resolve():
            shutil.move(str(generated), str(destination))
        profile_path = destination
        if profile_summary_rows is not None:
            summarize_profile(destination, profile_summary_rows, model_name, precision)
        for row in rows:
            row["profile_path"] = str(destination)
    return rows, clean_preds, cond_preds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="ImageNet validation root with 1,000 class/synset subfolders")
    parser.add_argument("--calibration-data-dir", type=Path, required=True,
                        help="Separate training split used only for static INT8 calibration")
    parser.add_argument("--class-index-json", type=Path,
                        help="Official index -> [synset, category] map for synset-named folders")
    parser.add_argument("--model", choices=["mobilenet_v3_small", "resnet18", "both"],
                        default="both")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--calibration-samples", type=int, default=100)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--out-csv", type=Path, default=Path("results/quantization_audit.csv"))
    parser.add_argument("--profile", action="store_true",
                        help="Save ORT JSON traces and an operator/provider summary")
    parser.add_argument("--profile-dir", type=Path, default=Path("results/profiles"))
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    if min(args.samples, args.calibration_samples, args.timing_repeats) <= 0:
        parser.error("--samples, --calibration-samples, and --timing-repeats must be positive")
    if not args.data_dir.is_dir():
        parser.error(f"ImageNet data directory does not exist: {args.data_dir}")
    if not args.calibration_data_dir.is_dir():
        parser.error(f"Calibration data directory does not exist: {args.calibration_data_dir}")
    if args.data_dir.resolve() == args.calibration_data_dir.resolve():
        parser.error("Calibration and evaluation must use distinct split directories")

    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"] if args.cpu_only else [
        *(["CUDAExecutionProvider"] if "CUDAExecutionProvider" in available else []),
        "CPUExecutionProvider",
    ]
    hardware = torch.cuda.get_device_name(0) if torch.cuda.is_available() else (platform.processor() or "CPU")
    model_names = ["mobilenet_v3_small", "resnet18"] if args.model == "both" else [args.model]
    all_rows = []
    profile_summary = []
    for model_name in model_names:
        model, weights = load_model_and_weights(model_name)
        categories = weights.meta["categories"]
        if len(categories) != 1000:
            raise ValueError(f"Expected 1,000 ImageNet categories for {model_name}; got {len(categories)}")
        aligned, alignment = build_aligned_samples(
            args.data_dir, categories, args.class_index_json, args.samples, args.seed
        )
        calibration_aligned, calibration_alignment = build_aligned_samples(
            args.calibration_data_dir, categories, args.class_index_json,
            args.calibration_samples, args.seed + 1
        )
        if len(calibration_aligned) < args.calibration_samples:
            raise ValueError(
                f"Only {len(calibration_aligned)} calibration images available; "
                f"need {args.calibration_samples}. Provide more images or reduce calibration samples."
            )
        # Check complete source splits, not only the selected benchmark/calibration
        # subsets, so a duplicate elsewhere in either role cannot cross the boundary.
        complete_evaluation_paths = image_paths(args.data_dir)
        complete_calibration_paths = image_paths(args.calibration_data_dir)
        evaluation_hashes, calibration_hashes = validate_split_isolation(
            complete_evaluation_paths, complete_calibration_paths
        )
        manifest_dir = Path("results/manifests")
        write_manifest(manifest_dir / f"{model_name}_calibration.csv",
                       [(path,) for path, _ in calibration_aligned], include_labels=False)
        write_manifest(manifest_dir / f"{model_name}_evaluation.csv", aligned, include_labels=True)
        print(f"{model_name}: complete split isolation passed by resolved path and SHA-256 "
              f"({len(complete_evaluation_paths)} evaluation, {len(complete_calibration_paths)} calibration); "
              f"calibration mapping: {calibration_alignment}")
        samples = []
        preprocess = make_preprocess(weights)
        for path, label in aligned:
            with Image.open(path) as image:
                samples.append((image.convert("RGB").copy(), label))
        print(f"{model_name}: verified {alignment}; evaluating {len(samples)} images")

        paths = export_models(model, model_name, Path("models"))
        # Calibration is label-free and comes from the distinct training split.
        calib_paths = [path for path, _ in calibration_aligned]
        if not calib_paths:
            raise ValueError("No images available for static quantization calibration")
        reader_session = ort.InferenceSession(str(paths["fp32"]), providers=["CPUExecutionProvider"])
        run_reader = ImageNetCalibrationReader(calib_paths, reader_session.get_inputs()[0].name, preprocess)
        quantize_static(model_input=str(paths["fp32"]), model_output=str(paths["int8_static"]),
                        calibration_data_reader=run_reader, quant_format=QuantFormat.QDQ,
                        weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)

        baseline_clean = None
        baseline_cond = None
        for precision in PRECISIONS:
            rows, clean, conditions = benchmark_session(
                paths[precision], precision, model_name, samples, preprocess, providers,
                args.seed, args.profile_dir, args.profile,
                fp32_clean=baseline_clean, fp32_cond=baseline_cond,
                profile_summary_rows=profile_summary,
                hardware=hardware, alignment=alignment,
                timing_repeats=args.timing_repeats,
            )
            if precision == "fp32":
                baseline_clean, baseline_cond = clean, conditions
            all_rows.extend(rows)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_mode = "a" if args.append and args.out_csv.exists() else "w"
    with args.out_csv.open(write_mode, newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, lineterminator="\n")
        if write_mode == "w":
            writer.writeheader()
        else:
            with args.out_csv.open(newline="", encoding="utf-8") as existing:
                if next(csv.reader(existing), []) != list(CSV_FIELDS):
                    raise ValueError(f"Cannot append: {args.out_csv} has an incompatible CSV header")
        writer.writerows(all_rows)

    if args.profile:
        profile_dir = args.profile_dir
        profile_dir.mkdir(parents=True, exist_ok=True)
        summary_path = profile_dir / "provider_operator_summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as file:
            fields = ("model", "precision", "provider", "op_name", "node_event_count", "profile_path")
            writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(profile_summary)
        print(f"Saved operator/provider summary to {summary_path.resolve()}")
    print(f"Saved {len(all_rows)} measured rows to {args.out_csv.resolve()}")


if __name__ == "__main__":
    main()
