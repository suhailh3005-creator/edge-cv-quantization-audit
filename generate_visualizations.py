"""Generate the benchmark charts from the measured audit CSV."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


PRECISIONS = ("fp32", "fp16", "int8_dyn", "int8_static")
MODEL_LABELS = {"mobilenet_v3_small": "MobileNetV3-Small", "resnet18": "ResNet18"}
PRECISION_COLORS = {
    "fp32": "#007f86",
    "fp16": "#c14b37",
    "int8_dyn": "#b07b00",
    "int8_static": "#4f6db8",
}
PRECISION_MARKERS = {"fp32": "o", "fp16": "s", "int8_dyn": "^", "int8_static": "D"}
CORRUPTIONS = ("gaussian_noise", "motion_blur", "low_light", "jpeg")


def load_data(path):
    frame = pd.read_csv(path)
    required = {
        "model", "sample_count", "batch_size", "model_size_mb", "precision",
        "corruption", "severity", "top1_acc", "fp32_clean_agree", "fp32_cond_agree",
        "p50_ms", "p95_ms", "alignment_verified", "hardware",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required benchmark fields: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError(f"No benchmark measurements found in {path}")
    frame["alignment_verified"] = frame["alignment_verified"].astype(str).str.casefold().isin(
        ("true", "1", "yes")
    )
    numeric = ["sample_count", "batch_size", "model_size_mb", "severity", "top1_acc",
               "fp32_clean_agree", "fp32_cond_agree", "p50_ms", "p95_ms"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="raise")
    if not frame["alignment_verified"].all():
        raise ValueError("This visualization set requires ImageNet class-index alignment verification")
    expected = set(PRECISIONS)
    incomplete = {
        model: expected - set(group["precision"])
        for model, group in frame.groupby("model")
        if expected - set(group["precision"])
    }
    if incomplete:
        raise ValueError(f"Missing measured precision modes: {incomplete}")
    return frame


def context_title(frame):
    models = ", ".join(MODEL_LABELS.get(model, model) for model in sorted(frame["model"].unique()))
    sizes = ", ".join(str(int(value)) for value in sorted(frame["sample_count"].unique()))
    batches = ", ".join(str(int(value)) for value in sorted(frame["batch_size"].unique()))
    hardware = ", ".join(sorted(frame["hardware"].dropna().unique()))
    return f"{models} | N={sizes} | Batch-{batches} | {hardware}"


def precision_summary(frame):
    # Values repeat for each corruption; averaging keeps this CSV-driven while avoiding
    # hardcoded choices about which row is representative.
    return (frame.groupby(["model", "precision"], as_index=False)
            .agg(model_size_mb=("model_size_mb", "mean"),
                 p50_ms=("p50_ms", "mean"), p95_ms=("p95_ms", "mean")))


def plot_precision_tradeoffs(frame, output):
    summary = precision_summary(frame)
    models = sorted(summary["model"].unique())
    fig, axes = plt.subplots(len(models), 3, figsize=(15, max(4.2, 3.7 * len(models))),
                             squeeze=False, layout="constrained")
    metrics = (("model_size_mb", "Model size (MB)"), ("p50_ms", "p50 latency (ms)"),
               ("p95_ms", "p95 latency (ms)"))
    for row_index, model in enumerate(models):
        group = summary[summary["model"] == model].set_index("precision").reindex(PRECISIONS)
        for axis, (field, ylabel) in zip(axes[row_index], metrics):
            values = group[field].to_numpy(dtype=float)
            bars = axis.bar(np.arange(len(PRECISIONS)), values,
                            color=[PRECISION_COLORS[p] for p in PRECISIONS],
                            edgecolor="#263238", linewidth=0.7)
            axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
            axis.set_ylim(bottom=0)
            axis.set_xticks(np.arange(len(PRECISIONS)), labels=PRECISIONS,
                            rotation=20, ha="right")
            axis.set_ylabel(ylabel)
            axis.set_title(MODEL_LABELS.get(model, model))
            axis.grid(True, axis="y", alpha=0.22)
    fig.suptitle("Model footprint and latency vs precision\n" + context_title(frame), fontsize=12)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_corruption_degradation(frame, output):
    models = sorted(frame["model"].unique())
    fig, axes = plt.subplots(len(models), len(CORRUPTIONS),
                             figsize=(17, max(4.8, 4.0 * len(models))), squeeze=False,
                             layout="constrained", sharex=True)
    for row_index, model in enumerate(models):
        model_rows = frame[frame["model"] == model]
        for column_index, corruption in enumerate(CORRUPTIONS):
            axis = axes[row_index, column_index]
            section = model_rows[model_rows["corruption"] == corruption]
            clean = model_rows[model_rows["corruption"] == "clean"]
            for precision in PRECISIONS:
                values = section[section["precision"] == precision].sort_values("severity")
                baseline = clean.loc[clean["precision"] == precision, "top1_acc"].mean()
                axis.plot(values["severity"], values["top1_acc"],
                          color=PRECISION_COLORS[precision], marker=PRECISION_MARKERS[precision],
                          linewidth=1.7, label=precision)
                axis.axhline(baseline, color=PRECISION_COLORS[precision], linestyle=":",
                             linewidth=0.7, alpha=0.55)
            axis.set_title(f"{MODEL_LABELS.get(model, model)}: {corruption.replace('_', ' ')}")
            axis.set_xticks((1, 2, 3))
            axis.set_xlim(0.8, 3.2)
            axis.set_ylim(0, 100)
            axis.grid(True, alpha=0.22)
            if column_index == 0:
                axis.set_ylabel("ImageNet top-1 accuracy (%)")
            if row_index == len(models) - 1:
                axis.set_xlabel("Corruption severity (clean baseline shown dotted)")
    fig.suptitle("Corruption degradation across severity\n" + context_title(frame), fontsize=12)
    handles = [Line2D([0], [0], color=PRECISION_COLORS[p], marker=PRECISION_MARKERS[p], label=p)
               for p in PRECISIONS]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(PRECISIONS), frameon=False)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def is_pareto(row, candidates):
    for _, other in candidates.iterrows():
        if other.name == row.name:
            continue
        no_worse = (other["p50_ms"] <= row["p50_ms"] and
                    other["model_size_mb"] <= row["model_size_mb"] and
                    other["top1_acc"] >= row["top1_acc"])
        strictly_better = (other["p50_ms"] < row["p50_ms"] or
                           other["model_size_mb"] < row["model_size_mb"] or
                           other["top1_acc"] > row["top1_acc"])
        if no_worse and strictly_better:
            return False
    return True


def plot_latency_accuracy(frame, output):
    clean = frame[frame["corruption"] == "clean"].copy()
    clean = (clean.groupby(["model", "precision"], as_index=False)
             .agg(top1_acc=("top1_acc", "mean"),
                  fp32_clean_agree=("fp32_clean_agree", "mean"),
                  p50_ms=("p50_ms", "mean"), p95_ms=("p95_ms", "mean"),
                  model_size_mb=("model_size_mb", "mean")))
    use_accuracy = bool(frame["alignment_verified"].all())
    y_field = "top1_acc" if use_accuracy else "fp32_clean_agree"
    ylabel = "Clean ImageNet top-1 accuracy (%)" if use_accuracy else "Agreement with FP32 clean (%)"
    front = [row for _, row in clean.iterrows() if is_pareto(row, clean)]

    fig, axis = plt.subplots(figsize=(10, 7), layout="constrained")
    sizes = 60 + clean["model_size_mb"] * 18
    scatter = axis.scatter(clean["p50_ms"], clean[y_field], c=clean["model_size_mb"], s=sizes,
                           cmap="viridis", edgecolors="#263238", linewidths=0.7, zorder=3)
    label_positions = {
        ("mobilenet_v3_small", "fp32"): (0.8, 76),
        ("mobilenet_v3_small", "fp16"): (0.8, 55),
        ("mobilenet_v3_small", "int8_dyn"): (29, 5),
        ("mobilenet_v3_small", "int8_static"): (4.5, 5),
        ("resnet18", "fp32"): (5.0, 79),
        ("resnet18", "fp16"): (13.0, 55),
        ("resnet18", "int8_dyn"): (110.5, 72),
        ("resnet18", "int8_static"): (8.5, 73),
    }
    short_models = {"mobilenet_v3_small": "M-S", "resnet18": "R18"}
    for _, row in clean.iterrows():
        label_xy = label_positions.get((row["model"], row["precision"]))
        axis.annotate(f"{short_models.get(row['model'], row['model'])} {row['precision']}",
                      (row["p50_ms"], row[y_field]), xytext=label_xy,
                      textcoords="data", fontsize=8,
                      arrowprops={"arrowstyle": "-", "linewidth": 0.6, "color": "#555555"},
                      bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.82})
    for row in front:
        axis.scatter(row["p50_ms"], row[y_field], s=220, facecolors="none",
                     edgecolors="#d62728", linewidths=1.8, zorder=4)
    axis.set_xlim(left=0)
    axis.set_ylim(0, 100)
    axis.set_xlabel("Batch-1 p50 latency (ms)")
    axis.set_ylabel(ylabel)
    axis.set_title("Latency vs clean accuracy and model footprint\n" + context_title(frame))
    axis.grid(True, alpha=0.22)
    colorbar = fig.colorbar(scatter, ax=axis)
    colorbar.set_label("Model size (MB); marker size also scales with footprint")
    axis.legend(handles=[Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="none",
                                markeredgecolor="#d62728", label="Pareto-efficient")],
                frameon=False, loc="best")
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("results/quantization_audit.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    frame = load_data(args.csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_precision_tradeoffs(frame, args.out_dir / "precision_size_latency.png")
    plot_corruption_degradation(frame, args.out_dir / "corruption_degradation.png")
    plot_latency_accuracy(frame, args.out_dir / "pareto_latency_accuracy.png")
    print(f"Saved three CSV-driven charts from {args.csv.resolve()} to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
