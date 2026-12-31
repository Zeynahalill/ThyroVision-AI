"""Shared benchmark: accuracy, speed and resource usage for any trained model.

Usage:
    python -m evaluation.benchmark --checkpoints training/checkpoints/*/best_model.pth --precision fp32 fp16
"""

from __future__ import annotations

import argparse
import glob
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data_engineering import get_datasets
from evaluation.metrics import binarize, segmentation_metrics
from evaluation.model_loader import count_parameters, display_name, load_model, model_size_mb
from optimization.fp16 import InferenceRunner

try:
    import psutil
except ImportError:
    psutil = None


SPEED_KEYS = ("latency_ms", "latency_p50_ms", "latency_p95_ms", "fps", "gpu_peak_mb", "cpu_percent", "ram_mb")


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_accuracy(runner: InferenceRunner, loader: DataLoader, threshold: float = 0.5, log=None):
    """Mean metrics over the loader plus the stacked binary predictions."""
    sums: dict[str, float] = {}
    preds, n = [], 0
    total = len(loader.dataset)
    for batch in loader:
        pred = binarize(runner(batch["image"]), threshold).cpu()
        metrics = segmentation_metrics(pred, batch["mask"])
        for k in ("dice", "iou", "precision", "recall"):
            sums[k] = sums.get(k, 0.0) + metrics[k].sum().item()
        preds.append(pred.to(torch.uint8))
        n += pred.shape[0]
        if log:
            log(f"\r    accuracy {n}/{total}", end="")
    if log:
        log("")
    return {k: v / n for k, v in sums.items()}, torch.cat(preds)


def measure_speed(
    runner: InferenceRunner,
    image_size: int = 256,
    in_channels: int = 1,
    batch_size: int = 1,
    warmup: int = 10,
    runs: int = 50,
) -> dict[str, float]:
    """Latency per forward pass (ms), FPS and resource usage."""
    device = runner.device
    x = torch.randn(batch_size, in_channels, image_size, image_size, device=device)
    for _ in range(warmup):
        runner(x)
    _sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    proc = psutil.Process() if psutil else None
    if proc:
        proc.cpu_percent(None)

    times = []
    for _ in range(runs):
        start = time.perf_counter()
        runner(x)
        _sync(device)
        times.append((time.perf_counter() - start) * 1000)

    mean_ms = statistics.mean(times)
    return {
        "latency_ms": mean_ms,
        "latency_p50_ms": float(np.percentile(times, 50)),
        "latency_p95_ms": float(np.percentile(times, 95)),
        "fps": 1000.0 * batch_size / mean_ms,
        "gpu_peak_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
        "cpu_percent": proc.cpu_percent(None) if proc else None,
        "ram_mb": proc.memory_info().rss / 1024**2 if proc else None,
    }


def environment(device: torch.device) -> dict:
    env = {
        "torch": torch.__version__,
        "device": str(device),
        "cpu": platform.processor() or platform.machine(),
        "threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        env["cuda"] = torch.version.cuda
    return env


def expand(patterns: list[str]) -> list[str]:
    """Glob expansion inside Python, since PowerShell does not expand * for us."""
    paths = []
    for p in patterns:
        path, at, model = p.partition("@")
        found = sorted(glob.glob(path)) or [path]
        paths.extend(f + at + model for f in found)
    return paths


def run_benchmark(
    checkpoints: list[str],
    precisions: list[str],
    subset: str = "val",
    device: str = "auto",
    batch_size: int = 8,
    runs: int = 50,
    warmup: int = 10,
    image_size: int = 256,
    root: str = "data/raw/tn3k",
    split_file: str = "data/splits/tn3k_split.json",
    max_images: int | None = None,
    bf16_speed: bool = False,
    out_dir: str | Path | None = None,
    log=print,
    isolate_memory: bool = False,
) -> tuple[list[dict], dict]:
    dev = pick_device(device)
    dataset = get_datasets(root, split_file, image_size=image_size, augment=False)[subset]
    if max_images:
        dataset = Subset(dataset, range(min(max_images, len(dataset))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    env = environment(dev)
    log(f"Device: {env.get('gpu', env['cpu'])} | subset: {subset} ({len(dataset)} images)")

    rows = []
    for ckpt in checkpoints:
        path, _, model_name = str(ckpt).partition("@")
        # isolate_memory keeps only the runner's copy on the GPU, so gpu_peak_mb counts one model
        model, info = load_model(path, "cpu" if isolate_memory else dev, model_name or None)
        name = display_name(info)
        reference = None
        for precision in precisions:
            runner = InferenceRunner(model, dev, precision)
            log(f"  {name} [{runner.precision}] ...")
            acc, preds = evaluate_accuracy(runner, loader, log=log if log is print else None)
            if runner.precision == "bf16" and not bf16_speed:
                # CPUs without native BF16 are extremely slow at batch 1, so only accuracy is measured
                speed = dict.fromkeys(SPEED_KEYS)
                batch_speed = {"fps": None}
            else:
                speed = measure_speed(runner, image_size, 1, 1, warmup, runs)
                batch_speed = measure_speed(runner, image_size, 1, batch_size, warmup // 2 or 1, max(runs // 5, 5))
            row = {
                "model": name,
                "dtype": runner.precision,
                "subset": subset,
                **acc,
                "params": count_parameters(model),
                "size_mb": model_size_mb(runner.model),
                **speed,
                f"throughput_bs{batch_size}": batch_speed["fps"],
                "checkpoint": path,
            }
            if reference is None:
                reference = (acc, preds, speed["latency_ms"])
            else:
                row["dice_change"] = acc["dice"] - reference[0]["dice"]
                row["mask_agreement"] = (preds == reference[1]).float().mean().item()
                row["speedup"] = reference[2] / speed["latency_ms"] if speed["latency_ms"] else None
            rows.append(row)
            if out_dir:
                save_results(rows, env, out_dir)
            timing = f"{speed['latency_ms']:.1f} ms | {speed['fps']:.1f} FPS" if speed["latency_ms"] else "speed not measured"
            log(f"    Dice {acc['dice']:.4f} | {timing}")
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return rows, env


def to_markdown(rows: list[dict]) -> str:
    cols = [
        ("Model", "model", "{}"), ("dtype", "dtype", "{}"), ("Dice", "dice", "{:.4f}"),
        ("IoU", "iou", "{:.4f}"), ("Params (M)", "params", "{:.2f}"), ("Latency ms", "latency_ms", "{:.2f}"),
        ("p95 ms", "latency_p95_ms", "{:.2f}"), ("FPS", "fps", "{:.1f}"), ("Speedup", "speedup", "{:.2f}x"),
        ("Mask agree", "mask_agreement", "{:.4%}"), ("GPU MB", "gpu_peak_mb", "{:.0f}"),
    ]
    head = "| " + " | ".join(c[0] for c in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [head, sep]
    for r in rows:
        cells = []
        for _, key, fmt in cols:
            v = r.get(key)
            if v is None:
                cells.append("-")
            elif key == "params":
                cells.append(fmt.format(v / 1e6))
            else:
                cells.append(fmt.format(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_results(rows: list[dict], env: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out / "benchmark.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) + "\n")
    (out / "benchmark.json").write_text(json.dumps({"environment": env, "results": rows}, indent=2))
    (out / "benchmark.md").write_text(f"Environment: `{json.dumps(env)}`\n\n{to_markdown(rows)}\n")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark trained segmentation models.")
    p.add_argument("--checkpoints", nargs="+", required=True, help="checkpoint paths, * allowed; add @model for weights-only files")
    p.add_argument("--precision", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"])
    p.add_argument("--subset", default="val", choices=["val", "test"])
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--max-images", type=int, help="evaluate only the first N images (quick runs)")
    p.add_argument("--bf16-speed", action="store_true", help="also time BF16 on CPU (very slow without native support)")
    p.add_argument("--root", default="data/raw/tn3k")
    p.add_argument("--split-file", default="data/splits/tn3k_split.json")
    p.add_argument("--out", default="experiments/v2_evaluation")
    args = p.parse_args()

    rows, env = run_benchmark(
        expand(args.checkpoints), args.precision, args.subset, args.device, args.batch_size, args.runs, args.warmup,
        root=args.root, split_file=args.split_file, max_images=args.max_images,
        bf16_speed=args.bf16_speed, out_dir=args.out,
    )
    out = save_results(rows, env, args.out)
    print("\n" + to_markdown(rows))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
