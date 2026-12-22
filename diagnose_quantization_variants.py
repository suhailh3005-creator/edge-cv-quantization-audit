"""Controlled CPU-only MobileNet INT8 variants on identical inputs and calibration data."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
from onnxruntime.quantization import (
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

from benchmark import (
    ImageNetCalibrationReader,
    build_aligned_samples,
    classification_counts,
    load_model_and_weights,
    make_preprocess,
)


def compare(reference, candidate, labels):
    top1, top5 = classification_counts(candidate, labels)
    ref_top1 = np.argmax(reference, axis=1)
    pred_top1 = np.argmax(candidate, axis=1)
    return {
        "samples": int(len(labels)),
        "top1_acc_percent": 100 * top1 / len(labels),
        "top5_acc_percent": 100 * top5 / len(labels),
        "top1_agreement_percent": 100 * np.mean(ref_top1 == pred_top1),
        "logits_finite": bool(np.isfinite(candidate).all()),
        "logits_mae_vs_fp32": float(np.mean(np.abs(reference - candidate))),
        "logits_max_abs_error_vs_fp32": float(np.max(np.abs(reference - candidate))),
        "cosine_similarity_mean": float(np.mean(
            np.sum(reference * candidate, axis=1) /
            np.maximum(np.linalg.norm(reference, axis=1) * np.linalg.norm(candidate, axis=1), 1e-12)
        )),
    }


def run(path, tensors):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    return np.concatenate([session.run(None, {input_name: tensor[None]})[0] for tensor in tensors])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/imagenette2-160/val"))
    parser.add_argument("--calibration-data-dir", type=Path, default=Path("data/imagenette2-160/train"))
    parser.add_argument("--class-index-json", type=Path, default=Path("data/imagenette_class_index.json"))
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--calibration-samples", type=int, default=100)
    parser.add_argument("--out-json", type=Path, default=Path("results/quantization_variant_diagnostics.json"))
    args = parser.parse_args()

    _, weights = load_model_and_weights("mobilenet_v3_small")
    samples, alignment = build_aligned_samples(
        args.data_dir, weights.meta["categories"], args.class_index_json, args.samples, 42
    )
    calibration, _ = build_aligned_samples(
        args.calibration_data_dir, weights.meta["categories"], args.class_index_json,
        args.calibration_samples, 43
    )
    if len(calibration) != args.calibration_samples:
        raise ValueError("Insufficient training images for requested calibration sample count")
    tensors, labels = [], []
    preprocess = make_preprocess(weights)
    for image_path, label in samples:
        with Image.open(image_path) as image:
            tensors.append(preprocess(image.convert("RGB")).numpy().astype(np.float32))
        labels.append(label)
    labels = np.asarray(labels, dtype=np.int64)
    root = Path("models")
    fp32_path = root / "mobilenet_v3_small_fp32.onnx"
    conv_names = [node.name for node in onnx.load(str(fp32_path), load_external_data=False).graph.node
                  if node.op_type == "Conv"]
    midpoint = len(conv_names) // 2
    reference = run(fp32_path, tensors)
    result = {
        "alignment": alignment,
        "calibration_role": "Imagenette train, labels not supplied to reader",
        "evaluation_role": "Imagenette val development subset; previously exposed",
        "providers": ["CPUExecutionProvider"],
        "samples": len(labels),
        "calibration_samples": len(calibration),
        "reference_fp32": compare(reference, reference, labels),
        "variants": {},
    }
    dynamic_variants = {
        "dynamic_gemm_only": {"op_types_to_quantize": ["Gemm"]},
        "dynamic_conv_only": {"op_types_to_quantize": ["Conv"]},
        "dynamic_conv_first_half": {"op_types_to_quantize": ["Conv"],
                                     "nodes_to_quantize": conv_names[:midpoint]},
        "dynamic_conv_second_half": {"op_types_to_quantize": ["Conv"],
                                      "nodes_to_quantize": conv_names[midpoint:]},
        "dynamic_default_per_channel": {"per_channel": True},
    }
    for group_index, group in enumerate(np.array_split(conv_names, 6), start=1):
        dynamic_variants[f"dynamic_conv_group_{group_index}"] = {
            "op_types_to_quantize": ["Conv"], "nodes_to_quantize": list(group)
        }
    first_group = list(np.array_split(conv_names, 6)[0])
    for node_index, node_name in enumerate(first_group, start=1):
        dynamic_variants[f"dynamic_single_conv_{node_index:02d}"] = {
            "op_types_to_quantize": ["Conv"], "nodes_to_quantize": [node_name]
        }
    for node_index in (0, 1):
        dynamic_variants[f"dynamic_single_conv_{node_index + 1:02d}_per_channel"] = {
            "op_types_to_quantize": ["Conv"], "nodes_to_quantize": [conv_names[node_index]],
            "per_channel": True,
        }
        dynamic_variants[f"dynamic_single_conv_{node_index + 1:02d}_reduced_range"] = {
            "op_types_to_quantize": ["Conv"], "nodes_to_quantize": [conv_names[node_index]],
            "reduce_range": True,
        }
        dynamic_variants[f"dynamic_single_conv_{node_index + 1:02d}_symmetric_activation"] = {
            "op_types_to_quantize": ["Conv"], "nodes_to_quantize": [conv_names[node_index]],
            "extra_options": {"ActivationSymmetric": True},
        }
    for name, options in dynamic_variants.items():
        output_path = root / f"mobilenet_v3_small_{name}.onnx"
        quantize_dynamic(str(fp32_path), str(output_path), weight_type=QuantType.QInt8, **options)
        output = run(output_path, tensors)
        result["variants"][name] = {"quantizer_options": options, **compare(reference, output, labels)}

    reader_session = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    reader = ImageNetCalibrationReader(
        [path for path, _ in calibration], reader_session.get_inputs()[0].name, preprocess
    )
    static_variants = {
        "static_qdq_per_channel": {"quant_format": QuantFormat.QDQ, "per_channel": True,
                                    "activation_type": QuantType.QUInt8, "weight_type": QuantType.QInt8},
        "static_qoperator": {"quant_format": QuantFormat.QOperator, "per_channel": True,
                              "activation_type": QuantType.QUInt8, "weight_type": QuantType.QInt8},
        "static_qdq_signed_activation": {"quant_format": QuantFormat.QDQ, "per_channel": True,
                                          "activation_type": QuantType.QInt8, "weight_type": QuantType.QInt8},
        "static_first_conv_only": {"quant_format": QuantFormat.QDQ, "per_channel": True,
                                    "activation_type": QuantType.QUInt8, "weight_type": QuantType.QInt8,
                                    "nodes_to_quantize": [conv_names[0]]},
        "static_second_conv_only": {"quant_format": QuantFormat.QDQ, "per_channel": True,
                                     "activation_type": QuantType.QUInt8, "weight_type": QuantType.QInt8,
                                     "nodes_to_quantize": [conv_names[1]]},
    }
    for name, options in static_variants.items():
        output_path = root / f"mobilenet_v3_small_{name}.onnx"
        reader.rewind()
        quantize_static(str(fp32_path), str(output_path), reader,
                        calibrate_method=CalibrationMethod.MinMax, **options)
        output = run(output_path, tensors)
        result["variants"][name] = {"quantizer_options": {
            "quant_format": options["quant_format"].name,
            "per_channel": options["per_channel"],
            "activation_type": options["activation_type"].name,
            "weight_type": options["weight_type"].name,
            "calibration_method": "MinMax",
        }, **compare(reference, output, labels)}

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, row in result["variants"].items():
        print(f"{name}: acc={row['top1_acc_percent']:.1f}% agree={row['top1_agreement_percent']:.1f}% "
              f"cos={row['cosine_similarity_mean']:.5f} mae={row['logits_mae_vs_fp32']:.4f}")
    print(f"Saved variant results to {args.out_json}")


if __name__ == "__main__":
    main()
