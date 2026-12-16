import argparse
from collections import Counter
from pathlib import Path
import csv
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image


def infer_dummy_samples(model_path: str, n: int = 8) -> np.ndarray:
    model = onnx.load(model_path)
    inp = model.graph.input[0]
    dims = [d.dim_value if d.dim_value > 0 else 1 for d in inp.type.tensor_type.shape.dim]
    if len(dims) == 4:
        dims[0] = n
    else:
        dims = [n, 3, 224, 224]
    dtype_code = inp.type.tensor_type.elem_type
    if dtype_code == onnx.TensorProto.FLOAT16:
        np_dtype = np.float16
    elif dtype_code == onnx.TensorProto.UINT8:
        np_dtype = np.uint8
    elif dtype_code == onnx.TensorProto.INT8:
        np_dtype = np.int8
    else:
        np_dtype = np.float32
    rng = np.random.default_rng(42)
    if np.issubdtype(np_dtype, np.floating):
        return rng.standard_normal(dims).astype(np_dtype)
    info = np.iinfo(np_dtype)
    return rng.integers(info.min, info.max + 1, size=dims, dtype=np_dtype)


def preprocess_pil(img_path: Path, size: int = 224) -> np.ndarray:
    with Image.open(img_path) as im:
        im = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))


def load_dataset(samples_arg: str, labels_arg: str, limit: int = 200) -> tuple[np.ndarray, np.ndarray | None]:
    p = Path(samples_arg)
    if p.suffix == ".npy":
        samples = np.load(p)[:limit]
        labels = np.load(labels_arg)[:limit] if labels_arg else None
        return samples, labels
    if p.suffix == ".csv":
        xs, ys = [], []
        with p.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_file = Path(row["image"])
                if not img_file.exists():
                    continue
                xs.append(preprocess_pil(img_file))
                if "class_index" in row and row["class_index"] != "":
                    ys.append(int(row["class_index"]))
                if len(xs) >= limit:
                    break
        samples = np.stack(xs, axis=0) if xs else np.empty((0, 3, 224, 224), dtype=np.float32)
        labels = np.array(ys[: len(xs)], dtype=np.int64) if len(ys) == len(xs) and xs else None
        return samples, labels
    raise ValueError(f"Unsupported samples input: {samples_arg}")


def inspect_model(path: str, providers: list[str]) -> dict:
    model = onnx.load(path)
    op_counts = Counter(node.op_type for node in model.graph.node)
    sess = ort.InferenceSession(path, providers=providers)
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    return {
        "model": path,
        "providers": sess.get_providers(),
        "input": f"{inp.name} {inp.shape} ({inp.type})",
        "output": f"{out.name} {out.shape} ({out.type})",
        "nodes": len(model.graph.node),
        "op_counts": dict(sorted(op_counts.items())),
    }


def check_outputs(
    path: str,
    samples: np.ndarray,
    labels: np.ndarray | None,
    providers: list[str],
) -> dict:
    sess = ort.InferenceSession(path, providers=providers)
    inp_name = sess.get_inputs()[0].name
    expected_type = sess.get_inputs()[0].type
    x_data = samples
    if "float16" in expected_type and x_data.dtype != np.float16:
        x_data = x_data.astype(np.float16)
    elif "float" in expected_type and x_data.dtype != np.float32:
        x_data = x_data.astype(np.float32)
    elif "uint8" in expected_type and x_data.dtype != np.uint8:
        x_data = np.clip(x_data, 0, 255).astype(np.uint8)
    elif "int8" in expected_type and x_data.dtype != np.int8:
        x_data = np.clip(x_data, -128, 127).astype(np.int8)

    preds = []
    mins, maxs, means = [], [], []
    n = min(x_data.shape[0], 200)
    for i in range(n):
        x = x_data[i : i + 1]
        logits = sess.run(None, {inp_name: x})[0]
        mins.append(float(np.min(logits)))
        maxs.append(float(np.max(logits)))
        means.append(float(np.mean(logits)))
        preds.append(int(np.argmax(logits, axis=-1)[0]))
    preds_arr = np.array(preds)
    acc = float(np.mean(preds_arr == labels[:n])) if labels is not None else None
    return {
        "model": path,
        "evaluated": n,
        "top1_acc": acc,
        "top_pred_classes": Counter(preds_arr.tolist()).most_common(8),
        "logit_min": min(mins) if mins else None,
        "logit_max": max(maxs) if maxs else None,
        "logit_mean": float(np.mean(means)) if means else None,
        "nan_or_inf": bool(np.isnan(preds_arr).any() or np.isinf(preds_arr).any()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32", required=True)
    parser.add_argument("--int8-static", required=True)
    parser.add_argument("--int8-dyn", required=True)
    parser.add_argument("--samples", default="")
    parser.add_argument("--labels", default="")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if args.cuda
        else ["CPUExecutionProvider"]
    )
    if args.samples:
        samples, labels = load_dataset(args.samples, args.labels, limit=args.limit)
    else:
        samples = infer_dummy_samples(args.fp32, n=8)
        labels = np.load(args.labels)[:8] if args.labels else None

    for m in [args.fp32, args.int8_static, args.int8_dyn]:
        print("GRAPH:", inspect_model(m, providers))
        print("AUDIT:", check_outputs(m, samples, labels, providers))


if __name__ == "__main__":
    main()