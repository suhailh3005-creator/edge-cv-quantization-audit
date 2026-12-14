import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PRECISIONS = ("fp32", "fp16", "int8_dyn")
PRECISION_MARKERS = {"fp32": "o", "fp16": "s", "int8_dyn": "^"}
MODEL_COLORS = ("#007f86", "#c14b37", "#b07b00", "#4f6db8")


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    required = {
        "model",
        "precision",
        "corruption",
        "severity",
        "top1_acc",
        "p50_ms",
        "p95_ms",
    }
    missing = required.difference(rows[0]) if rows else required
    if missing:
        raise ValueError(f"CSV is empty or missing columns: {', '.join(sorted(missing))}")
    for row in rows:
        for field in ("severity", "top1_acc", "p50_ms", "p95_ms"):
            row[field] = float(row[field])
    return rows


def grouped_rows(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["precision"])].append(row)
    return groups


def plot_pareto(groups: dict, output: Path) -> None:
    models = sorted({model for model, _ in groups})
    colors = {model: MODEL_COLORS[index % len(MODEL_COLORS)] for index, model in enumerate(models)}
    fig, axis = plt.subplots(figsize=(9, 6), layout="constrained")
    for (model, precision), rows in sorted(groups.items()):
        clean_acc = next(row["top1_acc"] for row in rows if row["corruption"] == "clean")
        corrupted = [row["top1_acc"] for row in rows if row["corruption"] != "clean"]
        latency = float(np.mean([row["p50_ms"] for row in rows]))
        marker = PRECISION_MARKERS[precision]
        axis.scatter(latency, clean_acc, marker=marker, s=90, color=colors[model],
                     label=f"{model} {precision} clean")
        axis.scatter(latency, float(np.mean(corrupted)), marker=marker, s=90,
                     facecolors="none", edgecolors=colors[model], linewidths=1.8,
                     label=f"{model} {precision} corrupted mean")
    axis.set(title="Latency-accuracy trade-off", xlabel="Batch-1 p50 latency (ms)",
             ylabel="Top-1 accuracy (%)")
    axis.grid(True, alpha=0.25)
    axis.legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_corruption_degradation(groups: dict, output: Path) -> None:
    models = sorted({model for model, _ in groups})
    fig, axes = plt.subplots(len(models), 1, figsize=(12, max(4, 3.8 * len(models))),
                             squeeze=False, layout="constrained")
    for axis, model in zip(axes[:, 0], models):
        model_groups = {precision: groups[(model, precision)] for precision in PRECISIONS
                        if (model, precision) in groups}
        conditions = sorted(
            {(row["corruption"], int(row["severity"]))
             for rows in model_groups.values() for row in rows if row["corruption"] != "clean"}
        )
        labels = [f"{kind.replace('_', ' ')} S{severity}" for kind, severity in conditions]
        for precision, rows in model_groups.items():
            clean_acc = next(row["top1_acc"] for row in rows if row["corruption"] == "clean")
            indexed = {(row["corruption"], int(row["severity"])): row["top1_acc"]
                       for row in rows if row["corruption"] != "clean"}
            losses = [clean_acc - indexed[condition] for condition in conditions]
            axis.plot(labels, losses, marker=PRECISION_MARKERS[precision], linewidth=1.8,
                      label=precision)
        axis.axhline(0, color="#56616b", linewidth=0.8)
        axis.set(title=model, ylabel="Accuracy loss vs clean (pp)")
        axis.grid(True, axis="y", alpha=0.25)
        axis.tick_params(axis="x", labelrotation=35)
        axis.legend(frameon=False, ncol=3)
    axes[-1, 0].set_xlabel("Corruption and severity")
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_latency(groups: dict, output: Path) -> None:
    models = sorted({model for model, _ in groups})
    fig, axes = plt.subplots(len(models), 1, figsize=(9, max(4, 3.6 * len(models))),
                             squeeze=False, layout="constrained")
    precision_colors = dict(zip(PRECISIONS, ("#007f86", "#c14b37", "#b07b00")))
    for axis, model in zip(axes[:, 0], models):
        available = [precision for precision in PRECISIONS if (model, precision) in groups]
        positions = np.arange(len(available), dtype=float)
        width = 0.34
        for offset, field, label, hatch in ((-width / 2, "p50_ms", "p50", ""),
                                            (width / 2, "p95_ms", "p95", "//")):
            values = [float(np.mean([row[field] for row in groups[(model, precision)]]))
                      for precision in available]
            axis.bar(positions + offset, values, width=width,
                     color=[precision_colors[precision] for precision in available],
                     edgecolor="#263238", hatch=hatch, label=label)
        axis.set(title=model, ylabel="Latency (ms)",
                 xticks=positions, xticklabels=available)
        axis.grid(True, axis="y", alpha=0.25)
        axis.legend(frameon=False)
    axes[-1, 0].set_xlabel("Precision")
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("results/quantization_audit.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    groups = grouped_rows(load_rows(args.csv))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_pareto(groups, args.out_dir / "pareto_latency_accuracy.png")
    plot_corruption_degradation(groups, args.out_dir / "corruption_degradation.png")
    plot_latency(groups, args.out_dir / "latency_p50_p95.png")
    print(f"Saved three visualizations to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()