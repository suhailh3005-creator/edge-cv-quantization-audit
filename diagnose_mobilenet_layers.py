"""Compare intermediate Conv outputs of MobileNet FP32 and dynamic INT8 on identical inputs."""
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

from benchmark import build_aligned_samples, load_model_and_weights, make_preprocess


def expose_outputs(model_path, names, destination):
    model = onnx.shape_inference.infer_shapes(onnx.load(str(model_path)))
    value_info = {value.name: value for value in
                  (*model.graph.input, *model.graph.output, *model.graph.value_info)}
    available = [name for name in names if name in value_info]
    missing = sorted(set(names) - set(available))
    for name in available:
        value = onnx.ValueInfoProto()
        value.CopyFrom(value_info[name])
        if name not in {out.name for out in model.graph.output}:
            model.graph.output.append(value)
    onnx.save(model, str(destination))
    return available, missing


def main():
    root = Path(".")
    _, weights = load_model_and_weights("mobilenet_v3_small")
    selected, alignment = build_aligned_samples(
        root / "data/imagenette2-160/val", weights.meta["categories"],
        root / "data/imagenette_class_index.json", 20, 42
    )
    preprocess = make_preprocess(weights)
    tensors = []
    for path, _ in selected:
        with Image.open(path) as image:
            tensors.append(preprocess(image.convert("RGB")).numpy()[None].astype(np.float32))

    fp32_path = root / "models/mobilenet_v3_small_fp32.onnx"
    quant_path = root / "models/mobilenet_v3_small_int8_dyn.onnx"
    graph = onnx.load(str(fp32_path), load_external_data=False).graph
    convs = [(node.name, node.output[0]) for node in graph.node if node.op_type == "Conv"]
    logits_name = graph.output[0].name
    names = [output for _, output in convs]

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        fp32_eval, fp32_missing = expose_outputs(fp32_path, names, temp / "fp32.onnx")
        int8_eval, int8_missing = expose_outputs(quant_path, names, temp / "int8.onnx")
        sessions = [ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                    for path in (temp / "fp32.onnx", temp / "int8.onnx")]
        arrays = [[], []]
        for session_index, session in enumerate(sessions):
            input_name = session.get_inputs()[0].name
            output_names = [logits_name, *names]
            for tensor in tensors:
                arrays[session_index].append(session.run(output_names, {input_name: tensor}))

    reference_logits = np.concatenate([row[0] for row in arrays[0]])
    candidate_logits = np.concatenate([row[0] for row in arrays[1]])
    layer_rows = []
    for index, (node_name, output_name) in enumerate(convs, start=1):
        ref = np.concatenate([row[index] for row in arrays[0]], axis=0).astype(np.float64)
        got = np.concatenate([row[index] for row in arrays[1]], axis=0).astype(np.float64)
        ref_flat, got_flat = ref.reshape(len(ref), -1), got.reshape(len(got), -1)
        denom = np.linalg.norm(ref_flat, axis=1) * np.linalg.norm(got_flat, axis=1)
        cosine = np.sum(ref_flat * got_flat, axis=1) / np.maximum(denom, 1e-12)
        layer_rows.append({
            "graph_order": index, "node": node_name, "output": output_name,
            "shape_per_sample": list(ref.shape[1:]),
            "mae": float(np.mean(np.abs(ref - got))),
            "max_abs_error": float(np.max(np.abs(ref - got))),
            "cosine_similarity_mean": float(np.mean(cosine)),
            "relative_l2_error": float(np.linalg.norm(ref - got) / max(np.linalg.norm(ref), 1e-12)),
        })
    final_cos = np.sum(reference_logits * candidate_logits, axis=1) / (
        np.maximum(np.linalg.norm(reference_logits, axis=1) * np.linalg.norm(candidate_logits, axis=1), 1e-12)
    )
    result = {
        "model": "mobilenet_v3_small", "comparison": "FP32 vs dynamic INT8, CPUExecutionProvider",
        "alignment": alignment, "samples": len(tensors), "evaluated_conv_outputs": len(layer_rows),
        "missing_fp32_intermediate_names": fp32_missing,
        "missing_int8_intermediate_names": int8_missing,
        "final_logits": {
            "mae": float(np.mean(np.abs(reference_logits - candidate_logits))),
            "cosine_similarity_mean": float(np.mean(final_cos)),
        },
        "conv_layers_in_graph_order": layer_rows,
        "first_layer_with_relative_l2_error_over_0_5": next(
            (row for row in layer_rows if row["relative_l2_error"] > 0.5), None
        ),
    }
    out_path = root / "results/mobilenet_layerwise_diagnostics.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Compared Conv outputs:", len(layer_rows), "missing names:", len(fp32_missing), len(int8_missing))
    print("Final logits:", result["final_logits"])
    for row in layer_rows:
        print(f"{row['graph_order']:02d} {row['node']}: relL2={row['relative_l2_error']:.4f} "
              f"cos={row['cosine_similarity_mean']:.4f} MAE={row['mae']:.4f}")
    print("Saved", out_path)


if __name__ == "__main__":
    main()
