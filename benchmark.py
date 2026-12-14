import argparse
import csv
import io
import os
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torchvision
from torchvision import transforms


def apply_corruption(img: Image.Image, kind: str, severity: int) -> Image.Image:
    if kind == "clean":
        return img
    if kind == "gaussian_noise":
        stds = [0.04, 0.08, 0.14]
        arr = np.asarray(img, dtype=np.float32) / 255.0
        noisy = np.clip(arr + np.random.normal(0.0, stds[severity - 1], arr.shape), 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).astype(np.uint8))
    if kind == "motion_blur":
        radii = [2, 4, 7]
        return img.filter(ImageFilter.GaussianBlur(radius=radii[severity - 1]))
    if kind == "low_light":
        factors = [0.65, 0.42, 0.22]
        return ImageEnhance.Brightness(img).enhance(factors[severity - 1])
    if kind == "jpeg":
        qualities = [60, 30, 12]
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=qualities[severity - 1])
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(f"Unknown corruption: {kind}")


def get_model_size_mb(onnx_path: Path) -> float:
    total_bytes = onnx_path.stat().st_size if onnx_path.exists() else 0
    ext_data = Path(f"{onnx_path}.data")
    if ext_data.exists():
        total_bytes += ext_data.stat().st_size
    return round(total_bytes / (1024.0 * 1024.0), 3)


def export_onnx(model_name: str, out_dir: Path, img_size: int = 224) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{model_name}_fp32.onnx"
    weights = torchvision.models.get_model_weights(model_name).DEFAULT
    model = torchvision.models.get_model(model_name, weights=weights).eval().cpu()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    return onnx_path


def quantize_fp16(fp32_path: Path, fp16_path: Path) -> Path:
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(str(fp32_path))
    model_fp16 = convert_float_to_float16(model, keep_io_types=True)
    onnx.save(model_fp16, str(fp16_path))
    return fp16_path


def quantize_int8_dynamic(fp32_path: Path, int8_path: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    return int8_path


def build_session(onnx_path: Path, prefer_cuda: bool = True) -> ort.InferenceSession:
    providers = []
    if prefer_cuda and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)


def benchmark_precision(
    model_name: str,
    precision_label: str,
    sess: ort.InferenceSession,
    size_mb: float,
    images: list[Image.Image],
    labels: list[int],
    preprocess: transforms.Compose,
    corruptions: list[tuple[str, int]],
    fp32_clean_preds: list[int] | None = None,
    fp32_cond_preds_map: dict[tuple[str, int], list[int]] | None = None,
    warmup_runs: int = 15,
    timed_runs: int = 100,
) -> tuple[list[dict], list[int], dict[tuple[str, int], list[int]]]:
    input_name = sess.get_inputs()[0].name
    is_fp16 = sess.get_inputs()[0].type == "tensor(float16)"
    dtype = np.float16 if is_fp16 else np.float32

    sample_tensor = preprocess(images[0]).unsqueeze(0).numpy().astype(dtype)
    for _ in range(warmup_runs):
        sess.run(None, {input_name: sample_tensor})

    latencies_ms = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: sample_tensor})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))
    mean_ms = float(np.mean(latencies_ms))

    rows = []
    out_clean_preds: list[int] = []
    out_cond_preds_map: dict[tuple[str, int], list[int]] = {}

    for c_name, sev in corruptions:
        correct = 0
        agree_clean = 0
        agree_cond = 0
        total = len(images)
        cond_preds: list[int] = []

        ref_cond = fp32_cond_preds_map.get((c_name, sev)) if fp32_cond_preds_map else None

        for idx, (img, target) in enumerate(zip(images, labels)):
            c_img = apply_corruption(img, c_name, sev)
            x = preprocess(c_img).unsqueeze(0).numpy().astype(dtype)
            logits = sess.run(None, {input_name: x})[0]
            pred = int(np.argmax(logits, axis=1)[0])
            cond_preds.append(pred)

            if pred == target:
                correct += 1
            if fp32_clean_preds is not None and pred == fp32_clean_preds[idx]:
                agree_clean += 1
            if ref_cond is not None and pred == ref_cond[idx]:
                agree_cond += 1

        if c_name == "clean" and sev == 0:
            out_clean_preds = cond_preds
        out_cond_preds_map[(c_name, sev)] = cond_preds

        acc = 100.0 * correct / max(total, 1)
        clean_agree_pct = 100.0 * agree_clean / max(total, 1) if fp32_clean_preds is not None else 100.0
        cond_agree_pct = 100.0 * agree_cond / max(total, 1) if ref_cond is not None else 100.0

        rows.append({
            "model": model_name,
            "sample_count": total,
            "model_size_mb": size_mb,
            "precision": precision_label,
            "corruption": c_name,
            "severity": sev,
            "top1_acc": round(acc, 2),
            "fp32_clean_agree": round(clean_agree_pct, 2),
            "fp32_cond_agree": round(cond_agree_pct, 2),
            "p50_ms": round(p50_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "mean_ms": round(mean_ms, 2),
            "providers": ",".join(sess.get_providers()),
        })

    return rows, out_clean_preds, out_cond_preds_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="mobilenet_v3_small")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--out-csv", type=str, default="results/quantization_audit.csv")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)

    weights = torchvision.models.get_model_weights(args.model).DEFAULT
    weight_transforms = weights.transforms()
    preprocess = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=weight_transforms.mean, std=weight_transforms.std),
    ])

    dataset = torchvision.datasets.CIFAR10(root="data", train=False, download=True)
    n = min(args.samples, len(dataset))
    images = [dataset[i][0].convert("RGB") for i in range(n)]
    labels = [int(dataset[i][1]) for i in range(n)]

    models_dir = Path("models")
    fp32_path = export_onnx(args.model, models_dir, args.img_size)
    fp16_path = quantize_fp16(fp32_path, models_dir / f"{args.model}_fp16.onnx")
    int8_path = quantize_int8_dynamic(fp32_path, models_dir / f"{args.model}_int8_dyn.onnx")

    corruptions = [
        ("clean", 0),
        ("gaussian_noise", 1),
        ("gaussian_noise", 2),
        ("gaussian_noise", 3),
        ("motion_blur", 1),
        ("motion_blur", 2),
        ("motion_blur", 3),
        ("low_light", 1),
        ("low_light", 2),
        ("low_light", 3),
        ("jpeg", 1),
        ("jpeg", 2),
        ("jpeg", 3),
    ]

    all_rows = []
    fp32_clean_preds: list[int] | None = None
    fp32_cond_preds_map: dict[tuple[str, int], list[int]] | None = None

    for label, path in [("fp32", fp32_path), ("fp16", fp16_path), ("int8_dyn", int8_path)]:
        size_mb = get_model_size_mb(path)
        sess = build_session(path, prefer_cuda=not args.cpu_only)
        # Reuse the same stochastic corruptions across precision modes so
        # agreement compares predictions on matching inputs.
        np.random.seed(42)
        rows, clean_p, cond_p_map = benchmark_precision(
            model_name=args.model,
            precision_label=label,
            sess=sess,
            size_mb=size_mb,
            images=images,
            labels=labels,
            preprocess=preprocess,
            corruptions=corruptions,
            fp32_clean_preds=fp32_clean_preds,
            fp32_cond_preds_map=fp32_cond_preds_map,
        )
        if label == "fp32":
            fp32_clean_preds = clean_p
            fp32_cond_preds_map = cond_p_map
        all_rows.extend(rows)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "sample_count",
        "model_size_mb",
        "precision",
        "corruption",
        "severity",
        "top1_acc",
        "fp32_clean_agree",
        "fp32_cond_agree",
        "p50_ms",
        "p95_ms",
        "mean_ms",
        "providers",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Saved benchmark results to {os.path.abspath(out_csv)}")


if __name__ == "__main__":
    main()
