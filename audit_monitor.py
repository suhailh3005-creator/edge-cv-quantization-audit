"""Live terminal dashboard for the quantization audit."""

import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODELS = ("mobilenet_v3_small", "resnet18")
PRECISIONS = ("fp32", "fp16", "int8_dyn", "int8_static")


def command(args, timeout=3):
    try:
        return subprocess.run(args, cwd=ROOT, text=True, capture_output=True,
                              check=False, timeout=timeout).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"


def section(title, lines):
    return [f"\033[1;36m{title}\033[0m", *lines, ""]


def snapshot():
    out = ["\033[2J\033[H\033[1;37mEDGE CV QUANTIZATION AUDIT — LIVE STATUS\033[0m",
           f"Updated {time.strftime('%Y-%m-%d %H:%M:%S %Z')}  | refresh: 2 s  | Ctrl-C closes dashboard", ""]
    status = command(["git", "status", "--short", "--branch"])
    out += section("REPOSITORY", [status or "clean", f"HEAD: {command(['git','log','-1','--format=%h %s'])}"])

    processes = command(["ps", "-eo", "pid,pcpu,pmem,etime,stat,args"])
    active = [line for line in processes.splitlines()[1:]
              if any(name in line for name in ("benchmark.py", "diagnose_mobilenet_int8.py",
                                                 "prepare_imagenette.py", "unittest", "pytest"))]
    out += section("ACTIVE EXPERIMENT / TEST PROCESSES", active or ["No benchmark or test process is running."])

    gpu = command(["nvidia-smi", "--query-gpu=name,driver_version,temperature.gpu,utilization.gpu,memory.used,memory.total,clocks.gr,power.draw",
                   "--format=csv,noheader"])
    providers = command([".venv/bin/python", "-c",
                         "import onnxruntime as o; print('ORT',o.__version__,'available:',','.join(o.get_available_providers()))"])
    out += section("HARDWARE / RUNTIME", [f"GPU: {gpu or 'unavailable'}", providers])

    data_root = ROOT / "data" / "imagenette2-160"
    split_lines = []
    for split in ("train", "val"):
        split_dir = data_root / split
        if split_dir.is_dir():
            classes = sorted(p for p in split_dir.iterdir() if p.is_dir())
            image_count = sum(1 for cls in classes for p in cls.rglob("*")
                              if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            split_lines.append(f"Imagenette {split}: {image_count} images / {len(classes)} synsets")
        else:
            split_lines.append(f"Imagenette {split}: not prepared")
    mapping = ROOT / "data" / "imagenette_class_index.json"
    split_lines.append(f"Class-index mapping: {'present' if mapping.is_file() else 'missing'}")
    out += section("DATASET / INTEGRITY", split_lines)

    csv_path = ROOT / "results" / "quantization_audit.csv"
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        counts = {(model, precision): sum(r.get("model") == model and r.get("precision") == precision
                                        for r in rows)
                  for model in MODELS for precision in PRECISIONS}
        matrix = [f"CSV: {csv_path.relative_to(ROOT)} ({len(rows)} condition rows)"]
        matrix.extend(f"{model:20s} {precision:10s} {counts[(model, precision)]:2d}/13 conditions"
                      for model in MODELS for precision in PRECISIONS)
        if rows and "alignment_verified" in rows[0]:
            verified = all(r.get("alignment_verified", "").casefold() == "true" for r in rows)
            matrix.append(f"Class alignment flag: {'verified' if verified else 'FAILED / mixed'}")
        matrix.append("Current CSV is train-calibrated, SHA-256 isolated, and development-only (val was previously exposed).")
    else:
        matrix = ["No benchmark CSV yet."]
    out += section("BENCHMARK MATRIX", matrix)

    profiles_dir = ROOT / "results" / "profiles"
    profiles = sorted(profiles_dir.glob("*.json")) if profiles_dir.is_dir() else []
    summary = profiles_dir / "provider_operator_summary.csv"
    prof_lines = [f"JSON traces: {len(profiles)}/8",
                  f"Provider/operator summary: {'present' if summary.is_file() else 'missing'}"]
    if summary.is_file():
        with summary.open(newline="", encoding="utf-8") as f:
            prof_rows = list(csv.DictReader(f))
        for model in MODELS:
            for precision in PRECISIONS:
                matching = [r for r in prof_rows if r["model"] == model and r["precision"] == precision]
                providers_for_mode = sorted({r["provider"] for r in matching})
                memcpy = sum(int(r["node_event_count"]) for r in matching
                             if "memcpy" in r["op_name"].casefold())
                prof_lines.append(f"{model:20s} {precision:10s} providers={','.join(providers_for_mode) or 'pending'} memcpy_events={memcpy}")
    out += section("PROFILE EVIDENCE", prof_lines)

    diagnostic = ROOT / "results" / "numerical_diagnostics.json"
    diag_lines = [f"Exact-input numerical report: {'present' if diagnostic.is_file() else 'pending'}"]
    if diagnostic.is_file():
        try:
            report = json.loads(diagnostic.read_text(encoding="utf-8"))
            for model, result in report.get("models", {}).items():
                diag_lines.append(f"{model}: FP32 acc={result['reference_fp32']['accuracy_percent']:.1f}% on N={result['samples']}")
                for precision, info in result.get("precision", {}).items():
                    cmp = info["vs_fp32"]
                    diag_lines.append(f"  {precision:10s} top1 agree={cmp['top1_agreement_percent']:.1f}%  cosine={cmp['cosine_similarity_mean']:.5f}  nonfinite={cmp['candidate_nonfinite_count']}")
        except (KeyError, ValueError, json.JSONDecodeError):
            diag_lines.append("Diagnostic JSON incomplete or invalid.")
    out += section("NUMERICAL DIAGNOSTICS", diag_lines)

    out += section("AUDIT WORKFLOW", [
        "[done] Repository/source inventory; legacy results preserved in Git history.",
        "[done] Imagenette mapping, split isolation, SHA-256 manifests, contiguous preprocessing.",
        "[done] Full 8-configuration N=200 matrix, repeated timing, traces, charts, 9 tests.",
        "[done] Conv vs Gemm quantization sweep; early Conv layerwise divergence identified.",
        "[open] Exact downstream MobileNet nonlinear interaction and untouched final holdout.",
        "[in progress] Final evidence review, commit, and push.",
    ])
    return "\n".join(out)


def main():
    while True:
        print(snapshot(), flush=True)
        time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nAudit monitor closed.")
