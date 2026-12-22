"""Compare quantized ONNX outputs on identical, weights-preprocessed images."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch

from benchmark import build_aligned_samples, load_model_and_weights, make_preprocess


def node_summary(path):
    model = onnx.load(str(path), load_external_data=False)
    counts = Counter(node.op_type for node in model.graph.node)
    input_info = []
    for value in model.graph.input:
        tensor_type = value.type.tensor_type
        input_info.append({"name": value.name, "elem_type": tensor_type.elem_type,
                           "shape": [d.dim_value or d.dim_param for d in tensor_type.shape.dim]})
    output_info = []
    for value in model.graph.output:
        tensor_type = value.type.tensor_type
        output_info.append({"name": value.name, "elem_type": tensor_type.elem_type,
                            "shape": [d.dim_value or d.dim_param for d in tensor_type.shape.dim]})
    return {"graph_nodes": len(model.graph.node), "op_counts": dict(sorted(counts.items())),
            "inputs": input_info, "outputs": output_info,
            "quantized_op_count": sum(count for op, count in counts.items()
                                      if op in {"ConvInteger", "MatMulInteger", "QLinearConv", "QLinearMatMul"}),
            "qdq_count": counts.get("QuantizeLinear", 0) + counts.get("DequantizeLinear", 0)}


def make_session(path, providers):
    session = ort.InferenceSession(str(path), providers=providers)
    signature = session.get_inputs()[0]
    dtype = np.float32 if signature.type == "tensor(float)" else np.float16
    return session, signature.name, dtype


def run_logits(session, input_name, dtype, samples):
    outputs = []
    for tensor in samples:
        output = session.run(None, {input_name: tensor[None, ...].astype(dtype, copy=False)})[0]
        outputs.append(np.asarray(output, dtype=np.float32))
    return np.concatenate(outputs, axis=0)


def summarize_logits(reference, candidate, labels):
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape or ref.ndim != 2:
        raise ValueError(f"Logit shape mismatch: FP32 {ref.shape}, candidate {cand.shape}")
    if len(labels) != len(ref):
        raise ValueError(f"Label/logit count mismatch: labels={len(labels)}, logits={len(ref)}")
    difference = cand - ref
    absolute = np.abs(difference)
    relative = absolute / np.maximum(np.abs(ref), 1e-8)
    denom = np.linalg.norm(ref, axis=1) * np.linalg.norm(cand, axis=1)
    cosine = np.divide(np.sum(ref * cand, axis=1), denom,
                       out=np.zeros_like(denom), where=denom != 0)
    ref_top1 = np.argmax(ref, axis=1)
    cand_top1 = np.argmax(cand, axis=1)
    ref_top5 = np.argsort(ref, axis=1)[:, -5:]
    cand_top5 = np.argsort(cand, axis=1)[:, -5:]
    return {
        "sample_count": int(len(labels)),
        "logit_shape": list(ref.shape),
        "candidate_nan_count": int(np.isnan(cand).sum()),
        "candidate_inf_count": int(np.isinf(cand).sum()),
        "candidate_logit_min": float(np.nanmin(cand)),
        "candidate_logit_max": float(np.nanmax(cand)),
        "candidate_logit_mean": float(np.nanmean(cand)),
        "mae": float(np.mean(absolute)),
        "max_abs_error": float(np.max(absolute)),
        "mean_relative_error": float(np.mean(relative)),
        "cosine_similarity_mean": float(np.mean(cosine)),
        "fp32_top1_accuracy_percent": float(100 * np.mean(ref_top1 == labels)),
        "candidate_top1_accuracy_percent": float(100 * np.mean(cand_top1 == labels)),
        "top1_agreement_percent": float(100 * np.mean(ref_top1 == cand_top1)),
        "top5_accuracy_percent": float(100 * np.mean([label in row for label, row in zip(labels, cand_top5)])),
        "top5_set_agreement_percent": float(100 * np.mean([
            len(set(ref_row).intersection(cand_row)) / 5 for ref_row, cand_row in zip(ref_top5, cand_top5)
        ])),
        "candidate_top_classes": Counter(cand_top1.tolist()).most_common(10),
        "reference_top_classes": Counter(ref_top1.tolist()).most_common(10),
    }


def compare_run(reference, candidate, labels):
    if not np.isfinite(candidate).all():
        bad = int((~np.isfinite(candidate)).sum())
    else:
        bad = 0
    metrics = summarize_logits(reference, candidate, labels)
    metrics["candidate_nonfinite_count"] = bad
    return metrics


def trace_summary(path):
    if not path.exists():
        return {"available": False}
    events = json.loads(path.read_text(encoding="utf-8"))
    counts = Counter()
    for event in events:
        args = event.get("args", {})
        if args.get("provider") and args.get("op_name"):
            counts[(args["provider"], args["op_name"])] += 1
    providers = Counter()
    for (provider, _), count in counts.items():
        providers[provider] += count
    memcpy = {f"{provider}:{op}": count for (provider, op), count in counts.items()
              if "memcpy" in op.casefold()}
    return {"available": True, "event_count": len(events),
            "node_event_count": sum(providers.values()), "nodes_by_provider": dict(providers),
            "node_events_by_provider_op": {f"{provider}:{op}": count
                                            for (provider, op), count in sorted(counts.items())},
            "memcpy_events": memcpy}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/imagenette2-160/val"))
    parser.add_argument("--class-index-json", type=Path,
                        default=Path("data/imagenette_class_index.json"))
    parser.add_argument("--model", choices=("mobilenet_v3_small", "resnet18", "both"),
                        default="mobilenet_v3_small")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--cross-provider", action="store_true",
                        help="Also compare CPU-only outputs against the benchmark provider session")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--profiles-dir", type=Path, default=Path("results/profiles"))
    parser.add_argument("--out-json", type=Path, default=Path("results/numerical_diagnostics.json"))
    args = parser.parse_args()

    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if not args.cpu_only and "CUDAExecutionProvider" in available:
        providers.insert(0, "CUDAExecutionProvider")
    model_names = ("mobilenet_v3_small", "resnet18") if args.model == "both" else (args.model,)
    result = {"onnxruntime_version": ort.__version__, "available_providers": available,
              "requested_providers": providers, "models": {}}

    for model_name in model_names:
        _, weights = load_model_and_weights(model_name)
        aligned, alignment = build_aligned_samples(
            args.data_dir, weights.meta["categories"], args.class_index_json, args.samples, args.seed
        )
        preprocess = make_preprocess(weights)
        images, labels = [], []
        for path, label in aligned:
            with Image.open(path) as image:
                tensor = preprocess(image.convert("RGB"))
            if tuple(tensor.shape) != (3, 224, 224) or tensor.dtype != torch.float32:
                raise ValueError(f"Unexpected preprocessed tensor {tuple(tensor.shape)} {tensor.dtype} for {path}")
            array = tensor.numpy()
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite preprocessed values in {path}")
            if not array.flags.c_contiguous:
                array = np.ascontiguousarray(array)
            images.append(array[None, ...])
            labels.append(label)
        labels = np.asarray(labels, dtype=np.int64)
        samples = np.concatenate(images, axis=0)
        if np.any(labels < 0) or np.any(labels >= len(weights.meta["categories"])):
            raise ValueError("Dataset label outside model output range")

        ref_path = args.models_dir / f"{model_name}_fp32.onnx"
        ref_session, ref_input, ref_dtype = make_session(ref_path, providers)
        reference = run_logits(ref_session, ref_input, ref_dtype, samples)
        model_info = {"alignment": alignment, "samples": int(len(labels)),
                      "label_indices": sorted(set(labels.tolist())), "weights_categories": [
                          weights.meta["categories"][int(i)] for i in sorted(set(labels.tolist()))
                      ], "preprocessed_shape": list(samples.shape[1:]),
                      "preprocessed_dtype": str(samples.dtype), "preprocessed_contiguous": bool(samples.flags.c_contiguous),
                      "reference_fp32": {"shape": list(reference.shape),
                                         "finite": bool(np.isfinite(reference).all()),
                                         "accuracy_percent": float(100 * np.mean(np.argmax(reference, axis=1) == labels))},
                      "precision": {}}

        for precision in ("fp32", "fp16", "int8_dyn", "int8_static"):
            model_path = args.models_dir / f"{model_name}_{precision}.onnx"
            session, input_name, dtype = make_session(model_path, providers)
            logits = run_logits(session, input_name, dtype, samples)
            graph = node_summary(model_path)
            profile = trace_summary(args.profiles_dir / f"{model_name}_{precision}.json")
            item = {"path": str(model_path), "configured_providers": session.get_providers(),
                    "graph": graph, "profile": profile,
                    "vs_fp32": compare_run(reference, logits, labels)}
            if args.cross_provider and not args.cpu_only and "CUDAExecutionProvider" in available:
                cpu_session, cpu_input, cpu_dtype = make_session(model_path, ["CPUExecutionProvider"])
                cpu_logits = run_logits(cpu_session, cpu_input, cpu_dtype, samples)
                item["cpu_vs_configured"] = {
                    "top1_agreement_percent": float(100 * np.mean(
                        np.argmax(logits, axis=1) == np.argmax(cpu_logits, axis=1))),
                    "mae": float(np.mean(np.abs(logits - cpu_logits))),
                    "max_abs_error": float(np.max(np.abs(logits - cpu_logits))),
                    "cosine_similarity_mean": float(np.mean(
                        np.sum(logits * cpu_logits, axis=1) /
                        np.maximum(np.linalg.norm(logits, axis=1) * np.linalg.norm(cpu_logits, axis=1), 1e-12)
                    )),
                }
            model_info["precision"][precision] = item
        result["models"][model_name] = model_info

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved numerical diagnostics to {args.out_json}")


if __name__ == "__main__":
    main()
